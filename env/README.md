# Environment: `llps-graph`

How to build the environment for this repository and check it.

| file | what it is |
|---|---|
| `environment.yml` | the conda specification, used to build a new environment |
| `requirements.lock.txt` | the exact versions, for an identical rebuild |
| `verify_env.py` | checks a built environment. Run it after every build. |

## Building it

```bash
conda env create -f env/environment.yml
conda activate llps-graph
python env/verify_env.py
```

The last line should read `All checks passed (0 warning(s)). Environment is equivalent to the reference.` Everything in the repository runs on CPU, and `environment.yml` installs the CPU build of torch. `verify_env.py` also times one training epoch over all 259 graphs and prints the time for information only.

## Building with a GPU

Only the torch build differs. Everything else can be installed from the lock file.

1. Check which CUDA version the driver supports.

```bash
nvidia-smi                      # driver and the highest CUDA version it supports
python -c "import sys; print(sys.version)"
```

2. Create the environment and install the matching torch first.

```bash
conda create -n llps-graph python=3.11 pip -y
conda activate llps-graph

# Look up the index URL for the CUDA version at
#   https://pytorch.org/get-started/locally/
# and the available builds at
#   https://download.pytorch.org/whl/
# For example, for CUDA 12.4:
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

3. Install everything else from the lock file, without the CPU torch pin.

```bash
grep -v 'torch==2.13.0+cpu' env/requirements.lock.txt \
  | grep -v 'download.pytorch.org' \
  > /tmp/req-nocuda.txt
pip install -r /tmp/req-nocuda.txt
```

4. Check the environment.

```bash
python env/verify_env.py --esm
```

Every check must pass. `verify_env.py` prints the CUDA build and the device when there is one.

### Optional PyG extensions

`torch-geometric` 2.3 and later needs only torch for everything this repository does, so its optional compiled extensions are not needed. If they are installed anyway, they must match the installed torch and CUDA versions exactly. Look up the current URL for those versions at <https://data.pyg.org/whl/>:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda)"
# then pick the matching wheel index from the page above
pip install pyg_lib torch_scatter torch_sparse -f https://data.pyg.org/whl/<matching>
```

## Known issues

### graphein and numpy

graphein requires `numpy<2`, and shap 0.51 requires `numpy>=2`. numpy 1.26.4 is installed to satisfy graphein. TreeSHAP runs with this combination, but `pip check` reports the conflict, and a strict resolver may refuse the environment.

graphein is needed only to rebuild `llps/data/aa_tables/*.csv` with `scripts/export_aa_features.py`. The rest of the code reads those CSV files and does not import graphein. If the resolver refuses the environment, graphein can be removed and `numpy>=2` installed. Run the tests afterwards (`python -m pytest tests`).

```bash
pip uninstall -y graphein && pip install 'numpy>=2'
```

### localCIDER builds from source

`localcider==0.1.21` is published as source only, so a C compiler (`gcc`) is needed when it is installed. It also installs `biopython`. Where packages cannot be built, build the wheel elsewhere and copy it:

```bash
pip wheel localcider==0.1.21 -w dist/
```

### localCIDER kappa and Omega

localCIDER returns `-1.0` when kappa or Omega is undefined, which happens for a peptide with no charged residues. In this dataset that is the case for 37% of positives and 10% of negatives. The `patterning` feature set therefore turns each into a value column, empty where undefined and filled in inside the model pipeline, and a `*_defined` flag. `raw_sentinel=True` passes `-1.0` through instead.

### ESM-2 needs network access on first use

`llps/data/embeddings.py` downloads `facebook/esm2_t6_8M_UR50D` (about 30 MB) from the Hugging Face Hub the first time it is used. Without internet access, download it elsewhere and copy the cache, or point `HF_HOME` at a shared folder:

```bash
export HF_HOME=/path/to/shared/hf-cache
```

Loading the model prints a list of unexpected and missing keys. It can be ignored. The language-model head is left out because the code loads `EsmModel`, which has none. The pooler is randomly initialized and is not used. Only `last_hidden_state` is read.

### Threads

Running many folds in parallel processes, for example with `joblib`, can start more threads than there are cores. Limit torch to one thread per process:

```bash
export OMP_NUM_THREADS=1
```
