# 1. Start with a secure, official base image (Ubuntu + Python)
FROM mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu20.04

# 2. Install any system tools (optional, e.g., gcc for compiling)
RUN apt-get update && apt-get install -y \
    build-essential \
    git

# 3. Install Python libraries
# (We can install directly here, or copy a requirements.txt file)
RUN pip install --no-cache-dir \
    pandas \
    numpy \
    scikit-learn \
    azureml \
    azureml-inference-server-http \
    azureml-ai-monitoring