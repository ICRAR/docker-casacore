
# DOCKER-CASACORE

This small project packs the various docker builds required to get a working casacore
installation with the Adios2StMan and MGARD compression enabled. Dysco is also enabled
and thus this image is well suited to investigate the compression of visibilities.

See also 
- [casacore](https://github.com/casacore/casacore) The casacore GIT repo.
- [ADIOS2](https://github.com/ornladios/ADIOS2) The ADIOS2 advanced I/O system.
- [MGARD](https://github.com/CODARcode/MGARD) The MGARD compression suite.

- [Teal-Implementation](https://github.com/uksrc-developers/adios-container) The singularity version from SKA-RC-Teal

## Usage
The package comes with a Makefile allowing an easy and straight forward way to build and run
the image.

```bash
Usage: make <target>

Targets:

help:               Show the help.
build-all:          Build the complete stack of images. This takes very long.
build-ubuntu-base:  Build the ubuntu base image
build-adios2-mgard: Build the adios2-mgard image
build-casacore:     Build the casacore image
build-all-rocm:     Build the complete stack of images for Setonix (or machines with Both Zen 3 CPUs and AMD GPUs)
build-all-cuda:     Build the complete stack of images for NVIDIA GPUs (Compute Capability 7.5 or higher)
start:              run the final image with optional CMD variable
stop:               stop the casacore container
test:               Run a simple test
release:            Create a new tag for release.
```
### Complete build
This will take pretty long, but hopefully the first two images don't have to be done too often. 

```bash
make build-all
```

It is also possible to build the individual images. Note that these are dependent on each other.

```bash
make build-ubuntu-base
make build-adios2-mgard
make build-casacore
make build-wsclean
```
The first image will be tagged `icrar/ubuntu-base`, the second `icrar/adios2-mgard`, the third `icrar/casacore` and the final `icrar/wsclean`.

### GPU Builds

#### ROCm
The ROCm containers are designed to run on the Pawsey Supercomputer Centre's Setonix Cluster, to build the `rocm` images run:

```bash
make build-all-rocm
```

Note this may take a while to build all containers for ROCm.

If you wish to build just one of the containers for ROCm, you can do this by running any of the following commands:

```bash
make build-ubuntu-base VARIANT=rocm
make build-adios2-mgard VARIANT=rocm
make build-casacore VARIANT=rocm
make build-wsclean VARIANT=rocm
```

Once you have built the containers, Pawsey prefers you to use apptainer/singularity containers on their platform. 
To build the singularity container, run the following command:

```bash
apptainer build wsclean-rocm.sif docker-daemon://icrar/wsclean:rocm
#  Alternatively you can create a tar with the docker image and use that to build the apptainer image
docker save icrar/wsclean:rocm > wsclean_rocm.tar
singularity build wsclean_rocm.sif docker-archive://wsclean_rocm.tar
```

Do note the ROCm container only contains the MGARD-X compression library, and does not include SZ2, or SZ3, if you wish to utilise those compression libraries, please use the CPU container.
If you wish to utilise the ROCm containers on a system that isn't Setonix you may need to adjust the compile options to best suit your system, and if you intend on running the
Docker containers, then you will also need to install the [AMD Container Toolkit](https://instinct.docs.amd.com/projects/container-toolkit/en/latest/container-runtime/installation.html). Please refer to the linked documentation for running the docker containers with AMD GPUs locally.

#### CUDA
The NVIDIA CUDA containers have been made with a system of Compute Capability 7.5 or higher in mind, do note to run the docker containers you will need to install the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Please refer to the linked documentation for running docker containers with NVIDIA GPUs locally.

```bash
make build-all-cuda
```

Like the ROCm builds you can do individual containers as well

```bash
make build-ubuntu-base VARIANT=cuda
make build-adios2-mgard VARIANT=cuda
make build-casacore VARIANT=cuda
make build-wsclean VARIANT=cuda
```

The CUDA containers have only the MGARD-X compression library built-in, in theory ZFP has a CUDA version, and the SZ compressor organisation also has the experimental cuSZ library which could be utilised, but neither ZFP nor cuSZ have been added to the container at this stage. Image Domain Gridding (IDG) support has also been added into this build of WSClean. Do note the CUDA container hasn't been thoroughly tested, so watch out for any quirks and shenanigans.

### Starting and stopping the casacore image
The package also contains a docker-compose file to enable running the casacore image using the
current user. It will mount the directory ~/scratch into the container in order to be able to
exchange data with the host file system.

```bash
make start [CMD=<cmd>] [MY_VOLUME=<path>]
```
This make target allows to override the default launching of ipython inside the docker container
using the `CMD` variable. For example
```bash
make start CMD=bash
```
will start a bash shell in the container. In the same way it is also possible to place an *executable* python script into the ~/scratch directory and execute it
```bash
make start CMD=/scratch/my_script.py
```
Using the `MY_VOLUME` variable it is possible to mount any host directory as /scratch inside the container to allow the exchange of data between the host and the container. For example
```bash
make start MY_VOLUME=~/data
```
would mount the data directory under your home directory as /scratch inside the container.

There is also a stop target available, which cleans up potentially 
orphan containers, although this should not happen in normal circumstances.
```bash
make stop
```

To make the singularity from this
```bash
docker save icrar/wsclean:latest > wsclean.tar
singularity build wsclean.sif docker-archive://wsclean.tar
```

There is also a test target, which produces two MeasurementSets using the Adios2 storage manager from the casacore C++ level and reads the data back using python-casacore. This makes sure that most of the stack is working correctly.
```bash
make test
```
