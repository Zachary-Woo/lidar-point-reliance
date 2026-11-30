# Setup

This is the full walkthrough for a new machine: the files to download, the environment, the first evaluation run, and how results get from Ubuntu back to Windows. The project overview and the results are in the [README](../README.md).

Nothing here trains a model. The steps fetch KITTI and the public checkpoints, build OpenPCDet, and reproduce the published AP before any measurement script runs.

## What a new machine has to fetch

The git checkout contains the code. It does not contain the KITTI clouds or the PointPillars weights. Those stay out of git on purpose. Download the four archives and the one checkpoint below, then build the environment. Ubuntu 22.04 is the version this project compiles on. A newer Ubuntu (the first attempt was 26.04) fails while building OpenPCDet against this CUDA 12.1 stack. On Windows, install that distro from PowerShell:

```powershell
wsl --install -d Ubuntu-22.04
```

That install adds a Linux terminal inside Windows. Windows calls it WSL (Windows Subsystem for Linux). Open **Ubuntu 22.04** from the Start menu. That window is not PowerShell, and it is not File Explorer. It has its own files. `$HOME` in that window is the Linux home folder, not `C:\Users\...`.

Every command after this is typed in the Ubuntu window unless the block is marked PowerShell. Run `nvidia-smi` first. It needs to list a GPU before the rest of this is worth doing.

Clone this repository onto the Linux filesystem.

```bash
sudo apt update
sudo apt install -y build-essential wget git unzip
git clone https://github.com/Zachary-Woo/lidar-point-reliance.git "$HOME/lidar-point-reliance"
```

The runnable code is `$HOME/lidar-point-reliance/OpenPCDet`. That folder already contains the CPU IoU fix and the measurement scripts. Do not replace it with a fresh clone of upstream OpenPCDet.

### KITTI archives

Download these four files from the [KITTI 3D object detection page](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d). The page asks for an email address before the downloads start. These are the only KITTI files this project uses. Leave the right-camera images, the development kit, road planes, and depth maps alone.


| Zip                        | Button on that page                                                  | Size  |
| -------------------------- | -------------------------------------------------------------------- | ----- |
| `data_object_calib.zip`    | Download camera calibration matrices of object data set              | 16 MB |
| `data_object_image_2.zip`  | Download left color images of object data set                        | 12 GB |
| `data_object_label_2.zip`  | Download training labels of object data set                          | 5 MB  |
| `data_object_velodyne.zip` | Download Velodyne point clouds, if you want to use laser information | 29 GB |


On a Windows plus Ubuntu setup, download and unpack these on Windows first, inside this project's `data/` folder. That folder is gitignored. Unpack each zip into its own directory so the Windows project contains:

```text
data/data_object_calib/training/calib/
data/data_object_calib/testing/calib/
data/data_object_image_2/training/image_2/
data/data_object_image_2/testing/image_2/
data/data_object_label_2/training/label_2/
data/data_object_velodyne/training/velodyne/
data/data_object_velodyne/testing/velodyne/
```

Each zip already contains `training/` and `testing/` paths, except the labels zip, which is training only. Leave the unpacked files on Windows. Ubuntu can read them from there. The `C:` drive, inside the Ubuntu window, is spelled `/mnt/c/`. A `D:` drive would be `/mnt/d/`. The rest of the path is the same folders, with `\` turned into `/`.

A Windows folder like this:

```text
C:\Users\Zachary\Desktop\lidar point reliance\data
```

is this path in Ubuntu:

```text
/mnt/c/Users/Zachary/Desktop/lidar point reliance/data
```

`Zachary` is a stand-in. Use your own Windows username, and use the real folder where the four zips were unpacked. Spaces stay in the path, so it has to be quoted. To have Ubuntu print the spelling for you, paste the Windows path into the Ubuntu window with single quotes:

```bash
wslpath -a 'C:\Users\Zachary\Desktop\lidar point reliance\data'
```

The line it prints is `WIN_DATA` below. The `ln -sfn` lines make shortcuts: the Ubuntu names point at the Windows folders. The files are not copied a second time. `data/kitti` has to stay where it is, because it already holds `ImageSets`. Point the shortcuts at `calib`, `image_2`, `label_2`, and `velodyne` inside `training/` and `testing/`. A shortcut of the whole `data/kitti` folder does not replace that existing folder, and the loader keeps reading an empty tree.

```bash
WIN_DATA="$(wslpath -a 'C:\Users\Zachary\Desktop\lidar point reliance\data')"
KITTI="$HOME/lidar-point-reliance/OpenPCDet/data/kitti"
mkdir -p "$KITTI/training" "$KITTI/testing"
ln -sfn "$WIN_DATA/data_object_calib/training/calib" "$KITTI/training/calib"
ln -sfn "$WIN_DATA/data_object_calib/testing/calib" "$KITTI/testing/calib"
ln -sfn "$WIN_DATA/data_object_image_2/training/image_2" "$KITTI/training/image_2"
ln -sfn "$WIN_DATA/data_object_image_2/testing/image_2" "$KITTI/testing/image_2"
ln -sfn "$WIN_DATA/data_object_label_2/training/label_2" "$KITTI/training/label_2"
ln -sfn "$WIN_DATA/data_object_velodyne/training/velodyne" "$KITTI/training/velodyne"
ln -sfn "$WIN_DATA/data_object_velodyne/testing/velodyne" "$KITTI/testing/velodyne"
```

Replace the `C:\Users\Zachary\...` path with yours before running that block. `ls "$WIN_DATA"` should list the four `data_object_*` folders. A machine that has no Windows drive can skip the shortcuts and unzip the four archives directly in `$KITTI` instead.

The tree that has to exist afterward:

```text
OpenPCDet/data/kitti/ImageSets/          # in the repo: train.txt, val.txt, test.txt
OpenPCDet/data/kitti/training/calib/
OpenPCDet/data/kitti/training/image_2/   # 7481 png files
OpenPCDet/data/kitti/training/label_2/
OpenPCDet/data/kitti/training/velodyne/  # 7481 bin files
OpenPCDet/data/kitti/testing/calib/
OpenPCDet/data/kitti/testing/image_2/
OpenPCDet/data/kitti/testing/velodyne/
```

The measurement reads the training split. KITTI val is a subset of those 7481 frames. The info command below also walks `testing/`, so those folders have to be there too. Check the training image count before continuing:

```bash
find "$KITTI/training/image_2" -name '*.png' | wc -l
```

That count is 7481 when `image_2` landed in the right place. `assert img_file.exists()` from `create_kitti_infos` means a zip extracted somewhere else and the loader is still looking at an empty `image_2` folder.

### PointPillars checkpoint

Download the KITTI PointPillars weights from the OpenPCDet model zoo. The row is PointPillar, Car moderate 3D AP@R11 77.28, labeled model-18M:

[https://drive.google.com/file/d/1wMxWTpU1qUoY3DsCH31WJmvJxcjFXKlm/view?usp=sharing](https://drive.google.com/file/d/1wMxWTpU1qUoY3DsCH31WJmvJxcjFXKlm/view?usp=sharing)

The browser will not name the file `pointpillar_7728.pth`. On Windows, rename the download and save it in this project as `OpenPCDet/checkpoints/pointpillar_7728.pth`. That `checkpoints` folder is gitignored. From Ubuntu, make a shortcut to that Windows file. This is the same `/mnt/c/` spelling as the data folders above: `C:\Users\Zachary\Desktop\lidar point reliance\OpenPCDet\checkpoints\pointpillar_7728.pth` becomes `/mnt/c/Users/Zachary/Desktop/lidar point reliance/OpenPCDet/checkpoints/pointpillar_7728.pth`. Put your real Windows path inside the quotes.

```bash
mkdir -p "$HOME/lidar-point-reliance/OpenPCDet/checkpoints"
ln -sfn "$(wslpath -a 'C:\Users\Zachary\Desktop\lidar point reliance\OpenPCDet\checkpoints\pointpillar_7728.pth')" \
  "$HOME/lidar-point-reliance/OpenPCDet/checkpoints/pointpillar_7728.pth"
```

`test.py` and the later scripts look for that filename.

## Environment

This is the stack that compiled and ran: Python 3.9, torch 2.1.2+cu121, spconv-cu121, and the CUDA 12.1 toolkit from conda. Closing the terminal does not remove the env. Later sessions only need `conda activate pcdet`. The `CUDA_HOME` exports are for the compile.

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p "$HOME/miniconda3"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda init bash
source ~/.bashrc
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
conda create -n pcdet python=3.9 -y
conda activate pcdet
pip install "numpy==1.26.4"
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
pip install spconv-cu121
conda install -c nvidia cuda-nvcc=12.1.105 cuda-cudart-dev=12.1.105 -y
CONDA_OVERRIDE_CUDA=12.1 conda install -c nvidia/label/cuda-12.1.0 cuda-libraries-dev -y
export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CUDA_HOME/bin:$PATH"
export LIBRARY_PATH="$CONDA_PREFIX/lib:${CONDA_PREFIX}/targets/x86_64-linux/lib:${LIBRARY_PATH:-}"
export CPATH="$CONDA_PREFIX/include:${CONDA_PREFIX}/targets/x86_64-linux/include:${CPATH:-}"
nvcc --version
cd "$HOME/lidar-point-reliance/OpenPCDet"
pip install -r requirements.txt
pip install "numpy==1.26.4"
pip install av2==0.2.0
pip install "kornia==0.5.8" --no-deps
pip install -e . --no-build-isolation
python -c "import pcdet; print(pcdet.__version__); print(pcdet.__file__)"
```

`nvcc --version` should report release 12.1. The import should print a `0.6.0` version and a path under `$HOME/lidar-point-reliance/OpenPCDet/pcdet/__init__.py`. `requirements.txt` can pull a newer NumPy, which is why 1.26.4 is installed again after it. `av2` is imported when the dataset package loads. `kornia` is installed with `--no-deps` so it does not replace the CUDA 12.1 torch build.

### Recorded environment

The numbers in the paper came from this machine and env (`pcdet`), recorded on Nov 26, 2026:

| Component | Version |
| --- | --- |
| GPU | NVIDIA GeForce RTX 4090, 24 GB |
| NVIDIA driver (Windows host, seen from WSL) | 610.88 |
| OS | Ubuntu 22.04 on WSL 2 |
| Python | 3.9.25 |
| torch | 2.1.2+cu121 (CUDA 12.1, cuDNN 8902) |
| nvcc | 12.1 (cuda_12.1.r12.1) |
| spconv-cu121 / cumm-cu121 | 2.3.8 / 0.7.11 |
| numpy | 1.26.4 |
| numba | 0.60.0 |
| scikit-image | 0.24.0 |
| pcdet | 0.6.0+233f849 (upstream OpenPCDet commit 233f849) |

### Files OpenPCDet's own `.gitignore` would hide

`OpenPCDet/.gitignore` ignores `*.yaml`, `*.sh` and every `data/` folder. Upstream OpenPCDet force-tracks its configs (`tools/cfgs/`), launch scripts (`tools/scripts/`) and dataset split files (`data/*/ImageSets/`) anyway, and this repo does the same. All of them are unmodified upstream files. A new file in one of those places has to be added with `git add -f`, or git will skip it without saying so.

## First run

Build the KITTI info files once. This also writes the train and test info files and a ground-truth database. The file the study reads is `kitti_infos_val.pkl`.

```bash
conda activate pcdet
cd "$HOME/lidar-point-reliance/OpenPCDet"
python -m pcdet.datasets.kitti.kitti_dataset create_kitti_infos tools/cfgs/dataset_configs/kitti_dataset.yaml
ls data/kitti/kitti_infos_val.pkl
ls checkpoints/pointpillar_7728.pth
```

Run the pretrained checkpoint on the KITTI val split. This does not train.

```bash
cd "$HOME/lidar-point-reliance/OpenPCDet/tools"
python test.py --cfg_file cfgs/kitti_models/pointpillar.yaml --batch_size 4 --ckpt "$HOME/lidar-point-reliance/OpenPCDet/checkpoints/pointpillar_7728.pth"
```

A finished run walks 3769 samples, loads the checkpoint, and writes

`OpenPCDet/output/kitti_models/pointpillar/default/eval/epoch_7728/val/default/result.pkl`.

The score to compare is Car moderate 3D AP@R11, which is **77.2898** against the published 77.28. Compare that R11 number only. Do not compare AP@R40 to 77.28. A `NumbaPerformanceWarning` about `parallel=True` is not a failure.

## PV-RCNN checkpoint

The cross-architecture comparison uses a second public checkpoint. Download the KITTI PV-RCNN weights from the OpenPCDet model zoo (the row with Car moderate 3D AP@R11 83.61):

[https://drive.google.com/file/d/1lIOq4Hxr0W3qsX83ilQv0nk1Cls6KAr-/view](https://drive.google.com/file/d/1lIOq4Hxr0W3qsX83ilQv0nk1Cls6KAr-/view)

Save it as `OpenPCDet/checkpoints/pv_rcnn_8369.pth`, the same way as the PointPillars file, and run `test.py` with `cfgs/kitti_models/pv_rcnn.yaml`, that checkpoint, and `--batch_size 2`:

```bash
python test.py --cfg_file cfgs/kitti_models/pv_rcnn.yaml --batch_size 2 --ckpt "$HOME/lidar-point-reliance/OpenPCDet/checkpoints/pv_rcnn_8369.pth"
```

`cross_detector.py` rebuilds edited forwards inside that same batch of 2, so a different batch size does not reproduce every saved box. It reads the saved predictions from

`OpenPCDet/output/kitti_models/pv_rcnn/default/eval/epoch_8369/val/default/result.pkl`.

The reproduced Car moderate 3D AP@R11 is **83.6974** against the published 83.61.

## Local change inside OpenPCDet

Stock KITTI eval computes rotated-box overlap with Numba CUDA. On WSL that path segfaults even when torch CUDA works. The replacement is already in this repo:

`OpenPCDet/pcdet/datasets/kitti/kitti_object_eval_python/rotate_iou.py`

The public function is still `rotate_iou_gpu_eval`. It now runs the same IoU on CPU Numba. `device_id` is accepted and ignored so existing callers stay valid. Identical boxes are treated as a full overlap, because the polygon clipper returns a bad area when two boxes share edges.

`OpenPCDet/pcdet/datasets/kitti/kitti_object_eval_python/eval.py` is unchanged. It imports `rotate_iou_gpu_eval` and uses it for the BEV overlap inside 3D matching. A checkout of this repo already has the CPU version, so there is nothing to copy over.

## Where the results go

These commands run on Ubuntu, from `OpenPCDet/tools`, after `conda activate pcdet`.

Each script already chooses the short result files. You do not sort or split them yourself. It writes those files into the Ubuntu copy of the repo:

```text
$HOME/lidar-point-reliance/results/detection_table/
```

Each script has its own stage folder under `results/`, listed in the script table in the README. That folder is on the Linux side, so File Explorer will not show it yet. The Windows project is a different copy of the same folders. After a script finishes, run this once in the Ubuntu window. It copies every stage folder onto the Windows project. Change the `C:\Users\Zachary\...` path to the real Windows project folder, the same way as the data step above.

```bash
WIN_PROJECT="$(wslpath -a 'C:\Users\Zachary\Desktop\lidar point reliance')"
mkdir -p "$WIN_PROJECT/results"
cp -a "$HOME/lidar-point-reliance/results/." "$WIN_PROJECT/results/"
```

Then open the Windows project in File Explorer and go to `results`, then the stage folder. Those are the results. Run the same copy again after a later stage. It refreshes the Windows folders.

The script also keeps bigger working files in `OpenPCDet/output/<stage>/` on Ubuntu, including `OpenPCDet/output/detection_table/per_detection_car.csv`. Later scripts read that Ubuntu folder. It is not copied to Windows, and OpenPCDet's `.gitignore` keeps it out of git. The `results/` folders above are the files that go into the git repo. Commit them from the Windows project after the copy.

Edits to a cloud are in memory. The scripts do not overwrite `training/velodyne` or `result.pkl`.
