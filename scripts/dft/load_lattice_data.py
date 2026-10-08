"""
Script to load saved atoms_list_lattice and num_list_lattice dictionaries.

The saved_data_before_DFT_<input_set>/ directories it reads are written by
scripts/dft/prepare_dft_inputs.py on the cluster, then copied to wherever this
file's sibling workflow_DFT.py runs (the local machine) -- see FILTERING.md
Part 2.

Usage: python load_lattice_data.py
"""

import pickle
import os
import glob

def load_lattice_data(data_type="before_DFT", input_set=None):
    """
    Load atoms_list_lattice and num_list_lattice dictionaries

    Args:
        data_type (str): Directory prefix; "before_DFT" reads
                        saved_data_before_DFT_* (the DFT inputs).
        input_set (str): Directory suffix, i.e. <input_set> for
                       saved_data_before_DFT_<input_set>. If None, the
                       alphabetically last matching directory is used.

    Returns:
        tuple: (atoms_list_lattice, num_list_lattice) dictionaries
    """

    if input_set is None:
        # Alphabetically last matching directory (NOT necessarily the newest)
        data_dirs = glob.glob(f'saved_data_{data_type}_*')
        if not data_dirs:
            raise FileNotFoundError(f"No saved_data_{data_type}_* directories found")
        data_dir = sorted(data_dirs)[-1]
        print(f"Using alphabetically last data directory: {data_dir}")
    else:
        data_dir = f'saved_data_{data_type}_{input_set}'
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"Data directory {data_dir} not found")

    # Load atoms_list_lattice
    atoms_file = f'{data_dir}/atoms_list_lattice.pkl'
    if not os.path.exists(atoms_file):
        raise FileNotFoundError(f"atoms_list_lattice.pkl not found in {data_dir}")

    with open(atoms_file, 'rb') as f:
        atoms_list_lattice = pickle.load(f)

    # Load num_list_lattice
    num_file = f'{data_dir}/num_list_lattice.pkl'
    if not os.path.exists(num_file):
        raise FileNotFoundError(f"num_list_lattice.pkl not found in {data_dir}")

    with open(num_file, 'rb') as f:
        num_list_lattice = pickle.load(f)

    return atoms_list_lattice, num_list_lattice

def list_available_data():
    """
    List all available saved data directories
    """
    data_dirs = glob.glob('saved_data_*')

    if not data_dirs:
        print("No saved data directories found")
        return

    print("Available saved data directories:")
    for data_dir in sorted(data_dirs):
        print(f"  {data_dir}")

        atoms_file = f'{data_dir}/atoms_list_lattice.pkl'
        if os.path.exists(atoms_file):
            try:
                with open(atoms_file, 'rb') as f:
                    atoms_list_lattice = pickle.load(f)
                print(f"    Lattices: {list(atoms_list_lattice.keys())}")
            except Exception as e:
                print(f"    Error reading: {e}")

if __name__ == "__main__":
    # List available data
    list_available_data()

    # Simple example
    try:
        atoms_list_lattice, num_list_lattice = load_lattice_data("before_DFT")
        print(f"\nLoaded before_DFT data with lattices: {list(atoms_list_lattice.keys())}")
    except FileNotFoundError:
        print("\nNo before_DFT data found. Run scripts/dft/prepare_dft_inputs.py first (FILTERING.md Part 1).")
