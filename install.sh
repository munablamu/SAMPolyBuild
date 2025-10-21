conda create -n sampoly python=3.12 -y
source activate sampoly

# Install PyTorch
pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121

# Install mmcv
pip install openmim
mim install mmcv>=2.2.0

# Install other dependencies
pip install -r requirements.txt

# Install pycocotools
cd pycocotools/PythonAPI
pip install . --no-build-isolation
