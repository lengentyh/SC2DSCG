"""DFT workflow for SC2DSCG post-generation-filtered 2D structures --
LOCAL-MACHINE submission script.

Runs on the LOCAL machine: wherever you invoke jobflow_remote.submit_flow
from, as distinct from the cluster where generation/filtering happens and
from the remote HPC worker (named by $JFR_WORKER) where VASP itself actually
executes. Only needs pymatgen + jobflow + jobflow-remote + atomate2 -- NOT
torch/torch_geometric/matminer/pyxtal/ase/smact (environment_dft.yml). This
script does no filtering itself; it only unpickles the pymatgen Structures that
scripts/dft/prepare_dft_inputs.py selected on the cluster and wrote to
saved_data_before_DFT_<input_set>/. Copy that directory to wherever you run
this script. See FILTERING.md for the full two-machine workflow and for what
the filters do.

SCREENING PROTOCOL, AND WHY IT IS COARSE
----------------------------------------
These relaxations are a deliberately coarse electronic-structure treatment for
high-throughput STRUCTURAL screening, following the logic used in SCIGEN. Their
job is to identify promising generated candidates for a later, more rigorous
evaluation -- NOT to determine magnetic ground states or final thermodynamic
quantities. Concretely:

  * PBE + PAW.
  * ENCUT = 1.3 x max(ENMAX) over the structure's POTCARs (via PREC = High).
  * Gamma-centred k-mesh at ~0.15 1/A in-plane spacing (kpoints_gamma_2d below),
    a single k-point along the slab normal.
  * Relax ion positions and the IN-PLANE lattice, out-of-plane lattice fixed,
    no symmetry imposed.
  * NON-spin-polarized (ISPIN = 1) even for transition metals -- a
    throughput/robustness tradeoff, documented at the setting itself.
  * No SOC, no DFT+U, no magnetic-order enumeration.

WHAT THIS MEANS FOR THE NUMBERS. These total energies are NOT on Materials
Project's scale and must not be used for hull energies or formation energies.
That is why the post-DFT chain screens on structure only -- monolayer, then
duplicates, then symmetry, then the motif's C_n -- and carries no hull filter.
All reported Stable/S.U.N. numbers come from the MLIP prescreen instead.

The jobflow-remote exec_config and worker names come from $JFR_EXEC_CONFIG /
$JFR_WORKER.

BEFORE RUNNING, edit the two settings marked "USER SETTINGS" below
(special_lattice_list and input_set). Then run with load_lattice_data.py (its
sibling in this folder) in the same working directory, alongside the
saved_data_before_DFT_<input_set>/ directory written by prepare_dft_inputs.py:
  export JFR_WORKER=<your jobflow-remote worker>
  python workflow_DFT.py
"""
import os
import sys
import jobflow_remote
from jobflow import job, Flow
import logging
from datetime import datetime
from atomate2.vasp.jobs.core import RelaxMaker
from atomate2.vasp.sets.core import RelaxSetGenerator
import pickle
from load_lattice_data import load_lattice_data
from pymatgen.io.vasp.inputs import Kpoints

# Configure logging with date in filename
current_date = datetime.now().strftime('%Y-%m-%d-%H-%M')
log_filename = f'workflow_DFT_submission_{current_date}.log'

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_filename),
        logging.StreamHandler()
    ]
)

# ---- USER SETTINGS --------------------------------------------------------
# The tags to submit, i.e. the keys of atoms_list_lattice.pkl (set by
# prepare_dft_inputs.py --tag). Edit to match what you actually prepared.
#
# ORDER MATTERS, but only as SUBMISSION order. Jobs are built and handed to
# jobflow-remote in this order, so they enter the queue in it and a roughly
# FIFO scheduler starts them in it -- put the cheapest motif first to validate
# the whole chain quickly. It is NOT a barrier:
# Flow(all_jobs) declares no inter-job dependencies, so trailing jobs of one tag
# can still be running when the next motif starts. For a hard barrier you
# would need jobflow dependencies (which idle nodes at each boundary) or
# `jf job set-priority` per motif.
special_lattice_list = ['cuprate', 'lieb_au', 'lieb_ag', 'kagome']

# The input set: suffix of saved_data_before_DFT_<input_set>/ (prepare_dft_inputs.py
# --out_dir). It is also the job-name prefix, <input_set>__<tag>_<i>th_struct, so
# results of different runs can never be mixed when extracted by name.
input_set = "my_input_set"
# ---------------------------------------------------------------------------

# load data (written on the cluster by scripts/dft/prepare_dft_inputs.py, then
# copied to this machine -- see FILTERING.md Part 2)
logging.info("Loading initial lattice data...")
# input_set pins the directory to saved_data_before_DFT_<input_set>. With
# input_set=None the loader globs saved_data_before_DFT_* and takes sorted(...)[-1]
# -- the ALPHABETICALLY last, not the newest -- so a stray leftover directory could
# silently win.
atoms_list_lattice, num_list_lattice = load_lattice_data(
    data_type="before_DFT", input_set=input_set)

# --- Setup ---
all_jobs = []
all_processing_outputs = []

# Job UUIDs of every tag, written once after the loop.
DFT_outputs = {}

logging.info("Starting to build the master flow...")

for special_lattice in special_lattice_list:
    logging.info(f"Building jobs for {special_lattice} lattice...")

    # get the atoms_list and num_list for the current lattice
    atoms_list = atoms_list_lattice[special_lattice]
    num_list   = num_list_lattice[special_lattice]

    def kpoints_gamma_2d(structure, dk=0.15):
        """Gamma-centred mesh at ~dk = 0.15 1/A in-plane, one point along z.

        Screening protocol: 0.15 1/A in-plane, about half the k-points of a
        0.1 1/A mesh, which a coarse structural screen can afford.
        kz = 1 because the slab is aperiodic along z -- with ~25 A of vacuum
        there is no dispersion to sample, and >1 would be wasted work.

        Note the interaction with ISYM = -1: symmetry is off, so every point in
        this mesh is computed explicitly with no reduction. Small in-plane
        cells therefore cost MORE k-points, not fewer (a ~4 A cell gives
        ~10x10, a ~3 A cell ~14x14), which is why the cheapest-looking structures are not always
        the cheapest to run.
        """
        b1, b2, b3 = structure.lattice.reciprocal_lattice.abc
        nx = max(1, round(b1/dk))
        ny = max(1, round(b2/dk))
        kz = 1
        return Kpoints.gamma_automatic(kpts=(nx, ny, kz))

    # Define jobs for the workflow for DFT
    nstruct_for_DFT = len(atoms_list)
    relax_jobs  = []

    for i in range(nstruct_for_DFT):
        structure = atoms_list[i] # pymatgen structure
        kobj      = kpoints_gamma_2d(structure, dk=0.15)
        maker     = RelaxMaker(
            input_set_generator=RelaxSetGenerator(
                user_incar_settings={
                    # ---- SCREENING PROTOCOL (see the module docstring) ----
                    # PBE + PAW. `GGA: None` REMOVES atomate2's injected
                    # GGA = "PS" (PBEsol) so the functional comes from the PAW
                    # PBE POTCAR, i.e. plain PBE. Do not write GGA = "PE".
                    "GGA": None,
                    # ENCUT = 1.3 x max(ENMAX) over this structure's POTCARs.
                    # That is exactly what PREC = High does, so ENCUT is left
                    # unset rather than hard-coded; the resolved value is
                    # recorded per run in extract_dft_results.py's
                    # `incar_of_record`. Confirm it once in a pilot OUTCAR.
                    "ENCUT": None,
                    "PREC": "High",
                    # Relax ion positions AND the in-plane lattice, with the
                    # out-of-plane lattice held fixed, and no symmetry imposed.
                    # ISIF = 3 relaxes the full cell; LATTICE_CONSTRAINTS is
                    # what pins c. NOTE: LATTICE_CONSTRAINTS is VASP >= 6 only
                    # -- on an older build it is silently ignored and the
                    # vacuum collapses. Check your VASP version before running.
                    "ISIF": 3,
                    "LATTICE_CONSTRAINTS": [True, True, False],
                    "ISYM": -1,
                    # NON-SPIN-POLARIZED BY DELIBERATE CHOICE, transition
                    # metals included. This is a throughput/robustness
                    # tradeoff, not an oversight: ISPIN = 2 costs ~2-3x and
                    # needs a MAGMOM guess per structure that we do not have
                    # for generated candidates, and a bad guess converges to a
                    # spurious low-spin state. Magnetic ground states are out
                    # of scope for screening and belong to the later, rigorous
                    # stage. Consequence: energies for magnetic materials are
                    # too high, so they must not be read as thermodynamics.
                    "ISPIN": 1,
                    # Coarse convergence, matched to the screening purpose.
                    # EDIFFG = -0.02 eV/A: a force criterion above the force
                    # noise floor of these settings, so relaxations can meet it
                    # within NSW. NELM = 100 is for robustness on
                    # the metallic motifs. IBRION = 2 (CG) is more robust than 1
                    # far from equilibrium, which as-generated geometries are.
                    "NSW": 150,
                    "IBRION": 2,
                    "EDIFF": 1e-5,
                    "EDIFFG": -0.02,
                    "NELM": 100,
                    "NELMDL": 10,
                    # ALGO = Fast (Davidson then RMM-DIIS) rather than the
                    # default blocked Davidson: fewer, cheaper SCF iterations
                    # on cells this size.
                    "ALGO": "Fast",
                    # SIGMA 0.1: wide enough smearing to converge the metallic
                    # motifs quickly. NOTE custodian's
                    # LargeSigmaHandler may reduce this during the run (when
                    # the smearing entropy term per atom is too large).
                    "SIGMA": 0.1,
                    "ISMEAR": 0,
                    "POTIM": 0.5,
                    # No SOC (LSORBIT unset), no DFT+U (LDAU unset), no
                    # magnetic-order enumeration. All deliberate omissions.
                    # Parallel layout sized for ONE 128-core node PER STRUCTURE
                    # (on an OverSubscribe=NO partition a node is never shared,
                    # so a smaller request would just idle the rest):
                    #   128 ranks / KPAR 16 = 8 ranks per k-group
                    #     8 ranks / NCORE 4 = NPAR 2 band groups
                    # k-point parallelism is the near-linear axis, so the node
                    # is spent there. Ranks must be a multiple of
                    # KPAR*NCORE = 64; adapt KPAR/NCORE to your nodes.
                    # NOTE: KPAR needs VASP >= 5.3.2 and NCORE >= 5.2.13.
                    "KPAR": 16,
                    "NCORE": 4,
                    # Minimize file output
                    "LWAVE": False,        # don't write WAVECAR at end
                    "LCHARG": False,       # don't write CHGCAR at end
                    "LAECHG": False,       # don't write AECCAR files
                    "LVTOT": False,        # don't write LOCPOT
                    "LELF": False,         # don't write ELF
                },
                user_kpoints_settings=kobj,
            )
        )

        relax_job = maker.make(structure)
        relax_job.name = f"{input_set}__{special_lattice}_{i}th_struct"  # run-specific job name

        relax_jobs.append(relax_job)
        DFT_outputs[f"{i}th DFT result of {special_lattice} lattice"] = relax_job.uuid # Collect the job's output *reference*

    # Add all relax_jobs to the main list
    all_jobs.extend(relax_jobs)

# save the DFT_outputs to a file
with open(f'DFT_outputs_{current_date}.pkl', 'wb') as f:
    pickle.dump(DFT_outputs, f)

# --- Build and Submit the Master Flow ---
logging.info(f"All DFT jobs created ({len(all_jobs)} total).")
master_flow = Flow(all_jobs)
master_flow.name = f"Master_DFT_Workflow_{current_date}"

logging.info("Master flow built. Connecting to jobflow-remote server...")

try:
    # Submit the Flow to the remote server. Worker and exec config are the names
    # in your jobflow-remote project config (see FILTERING.md section 2.3).
    worker = os.environ.get("JFR_WORKER")
    if not worker:
        sys.exit("Set JFR_WORKER to your jobflow-remote worker name (see FILTERING.md).")
    exec_config = os.environ.get("JFR_EXEC_CONFIG", "VASP_config")
    submission = jobflow_remote.submit_flow(master_flow, exec_config=exec_config, worker=worker)

    logging.info(f"--- Master Flow submitted successfully! ---")
    logging.info("---------------------------------------------")
    logging.info(f"Local submission log saved to: {log_filename}")
    logging.info("You can monitor remote progress with `jf job list`.")

except Exception as e:
    logging.error("!!! Flow submission FAILED !!!")
    logging.error(f"Error: {e}")
    logging.error("Check your jobflow-remote project config (~/.jfremote/<project>.yaml; "
                  "`jf project show` / `jf project check`, FILTERING.md 2.3) and the "
                  "connection to the jobflow-remote server.")
    sys.exit(1)
