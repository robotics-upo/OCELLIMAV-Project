# OCELLIMAV (ICRA 2019): inference with the two released CNN-BiGRU models and the
# geometric baseline (ROS 1 node). CPU only, no training.
#
#   docker build --progress=plain -t ocellimav:demo .
#   docker run --rm --init --network none ocellimav:demo      # offline demo
#
# Full Table I / Fig. 7 evaluation (about 0.9 GB, anonymous download):
#   bash docker/fetch_data.sh <data>
#   docker run --rm --init --network none --user "$(id -u):$(id -g)" -v <data>:/data:ro -v <out>:/out \
#     ocellimav:demo bash /opt/ocelli/docker/run_full.sh
FROM ubuntu:16.04

ADD https://raw.githubusercontent.com/ros/rosdistro/master/ros.key /tmp/ros.key
RUN chmod 644 /tmp/ros.key && apt-key add /tmp/ros.key \
 && echo "deb http://packages.ros.org/ros/ubuntu xenial main" > /etc/apt/sources.list.d/ros.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential ca-certificates python2.7 python2.7-dev libopenblas-dev liblapack-dev \
      ros-kinetic-roscpp ros-kinetic-catkin \
 && rm -rf /var/lib/apt/lists/* /tmp/ros.key

# README: Python 2.7, Keras 2.0, Theano 0.9; the .hdf5 files record keras_version 2.1.2
ADD https://bootstrap.pypa.io/pip/2.7/get-pip.py /tmp/get-pip.py
RUN python2.7 /tmp/get-pip.py "pip==20.3.4" "setuptools==44.1.1" "wheel==0.37.1" && rm /tmp/get-pip.py \
 && python2.7 -m pip install --no-cache-dir numpy==1.13.1 scipy==0.19.1 six==1.16.0 \
      h5py==2.7.1 Theano==0.9.0 Keras==2.1.2

# Geometric baseline: levmar as packaged by the authors, pinned
ADD https://codeload.github.com/robotics-upo/nonlinear_optimization/tar.gz/9ed3b98bffb9dce3468dd937f64777c794a01bf0 /tmp/nlo.tgz
COPY geometry_approach /opt/ocelli/geometry_approach
RUN mkdir -p /opt/ws/src && tar -xzf /tmp/nlo.tgz -C /tmp \
 && mv /tmp/nonlinear_optimization-*/levmar /opt/ws/src/ \
 && cp -r /opt/ocelli/geometry_approach/ocelli_optimizer /opt/ws/src/ \
 && rm -rf /tmp/nlo.tgz /tmp/nonlinear_optimization-* /opt/ws/src/ocelli_optimizer/data \
 # Only levmar of nonlinear_optimization is installed, so package.xml must name it (build order).
 # With the complete repository, as in the README, the original package.xml gives the right order.
 && sed -i 's/>splm</>levmar</' /opt/ws/src/ocelli_optimizer/package.xml \
 && . /opt/ros/kinetic/setup.sh && cd /opt/ws \
 && catkin_make -j2 -DCMAKE_BUILD_TYPE=Release \
 # Second binary: the released code does not set the measurement vector x; here it is zero.
 && cp -r src/ocelli_optimizer/src /opt/ws/zeroed \
 && sed -i 's/double \*x = new double\[n\];/double *x = new double[n]();/' zeroed/ocelliopt.hpp \
 && grep -q 'new double\[n\]();' zeroed/ocelliopt.hpp \
 && g++ -O3 -DNDEBUG -o /opt/ws/devel/lib/ocelli_optimizer/ocelliopt_node_zeroed zeroed/ocelliopt_node.cpp \
      -Isrc/levmar/include -I/opt/ros/kinetic/include -L/opt/ros/kinetic/lib -Ldevel/lib \
      -lroscpp -lrosconsole -lrostime -llevmar -llapack -lblas -lboost_system

COPY models /opt/ocelli/models
COPY docker /opt/ocelli/docker
ENV KERAS_BACKEND=theano \
    THEANO_FLAGS=device=cpu,floatX=float32,base_compiledir=/tmp/theano \
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HOME=/tmp PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN useradd -m ocelli
USER ocelli
WORKDIR /opt/ocelli
CMD ["bash", "/opt/ocelli/docker/run_demo.sh"]
