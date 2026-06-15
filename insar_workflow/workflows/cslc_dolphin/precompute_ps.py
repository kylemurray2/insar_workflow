import argparse
import os
import yaml
from pathlib import Path

# Force numpy math libraries to use a few threads per process,
# but we will rely mostly on python multiprocessing to saturate the CPUs 
# by running multiple bursts at the exact same time.
import multiprocessing
import concurrent.futures

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

from dolphin.workflows.config import DisplacementWorkflow
from dolphin.workflows._utils import _create_burst_cfg
from opera_utils import group_by_burst
from collections import defaultdict
import dolphin.ps
from dolphin.io import VRTStack
from dolphin import masking
from dolphin.workflows.wrapped_phase import _get_mask

def process_burst(args):
    """Worker function to process a single burst."""
    burst_id, cfg_dict = args
    cfg = DisplacementWorkflow(**cfg_dict)
    
    # Keep block shape moderate. The EagerLoader pre-fetches the next block,
    # so each worker holds ~2 full blocks of the SLC stack in RAM.
    # 4 workers × 2 × 512×512 × n_slcs × complex64 is manageable.
    large_block_shape = (512, 512)
    
    grouped_slc_files = group_by_burst(cfg.cslc_file_list)
    grouped_amp_dispersion_files = defaultdict(list)
    grouped_amp_mean_files = defaultdict(list)
    grouped_layover_shadow_mask_files = defaultdict(list)
    
    burst_cfg = _create_burst_cfg(
        cfg, burst_id, grouped_slc_files,
        grouped_amp_mean_files, grouped_amp_dispersion_files, grouped_layover_shadow_mask_files
    )
    burst_cfg.create_dir_tree()
    
    ps_output = burst_cfg.ps_options._output_file
    if ps_output.exists():
        return f"Skipped {burst_id}, already exists at {ps_output}"
        
    print(f"Starting Burst {burst_id}...")
    
    subdataset = burst_cfg.input_options.subdataset
    vrt_stack = VRTStack(
        burst_cfg.cslc_file_list,
        subdataset=subdataset,
        outfile=burst_cfg.work_directory / "slc_stack.vrt",
    )
    
    input_list = burst_cfg.cslc_file_list
    is_compressed = ["compressed" in str(f).lower() for f in input_list]
    non_compressed_slcs = [f for f, is_comp in zip(input_list, is_compressed) if not is_comp]
    
    layover_shadow_mask = burst_cfg.layover_shadow_mask_files[0] if burst_cfg.layover_shadow_mask_files else None
    
    mask_filename = _get_mask(
        output_dir=burst_cfg.work_directory,
        output_bounds=burst_cfg.output_options.bounds,
        output_bounds_wkt=burst_cfg.output_options.bounds_wkt,
        output_bounds_epsg=burst_cfg.output_options.bounds_epsg,
        like_filename=vrt_stack.outfile,
        layover_shadow_mask=layover_shadow_mask,
        cslc_file_list=non_compressed_slcs,
        subdataset=subdataset,
    )
    nodata_mask = masking.load_mask_as_numpy(mask_filename) if mask_filename else None
    
    # Actually run the PS module
    dolphin.ps.create_ps(
        reader=vrt_stack,
        like_filename=vrt_stack.outfile,
        output_file=ps_output,
        output_amp_mean_file=burst_cfg.ps_options._amp_mean_file,
        output_amp_dispersion_file=burst_cfg.ps_options._amp_dispersion_file,
        amp_dispersion_threshold=burst_cfg.ps_options.amp_dispersion_threshold,
        existing_amp_dispersion_file=None,
        nodata_mask=nodata_mask,
        existing_amp_mean_file=None,
        block_shape=large_block_shape,
        # tqdm disables its progress bar when position=None
    )
    
    return f"Finished Burst {burst_id} -> {ps_output}"

def precompute_ps(config_path: str):
    print(f"Loading configuration from {config_path}")
    
    # 4 workers × 4 OMP threads = 16 active threads on a 20-thread machine.
    # Conservative enough to avoid swap, aggressive enough to keep CPUs busy.
    max_workers = 4
    print(f"Allocating {max_workers} concurrent processes to saturate CPU.")
    
    with open(config_path, 'r') as f:
        cfg_dict = yaml.safe_load(f)
        cfg = DisplacementWorkflow(**cfg_dict)
        
    grouped_slc_files = group_by_burst(cfg.cslc_file_list)
    bursts = list(grouped_slc_files.keys())
    print(f"Found {len(bursts)} bursts to process for PS.")

    # Package arguments for the pool map
    tasks = [(burst_id, cfg_dict) for burst_id in bursts]
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        for result in executor.map(process_burst, tasks):
            print(result)

    print("\nAll PS computations complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Precompute PS masks concurrently")
    parser.add_argument("config_yaml")
    args = parser.parse_args()
    precompute_ps(args.config_yaml)
