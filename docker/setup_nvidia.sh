#!/usr/bin/env bash
# Let Docker containers use the NVIDIA GPU (NVIDIA's documented apt install). Asks for your password.
set -euo pipefail
sudo systemctl enable --now docker   # first, so Docker works even if the NVIDIA part fails
key=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor --yes -o "$key"
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed "s#deb https://#deb [signed-by=$key] https://#g" \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list > /dev/null
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
echo "ALL DONE - no reboot needed"
