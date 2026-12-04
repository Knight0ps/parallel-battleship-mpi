FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libopenmpi-dev \
    openmpi-bin \
    openssh-client \
    openssh-server \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir mpi4py==4.1.2

RUN useradd -m -s /bin/bash mpiuser \
    && mkdir -p /var/run/sshd /home/mpiuser/.ssh \
    && ssh-keygen -t ed25519 -f /home/mpiuser/.ssh/id_ed25519 -N "" \
    && cp /home/mpiuser/.ssh/id_ed25519.pub /home/mpiuser/.ssh/authorized_keys \
    && printf "Host *\n  StrictHostKeyChecking no\n  UserKnownHostsFile /dev/null\n  LogLevel ERROR\n" > /home/mpiuser/.ssh/config \
    && chmod 700 /home/mpiuser/.ssh \
    && chmod 600 /home/mpiuser/.ssh/id_ed25519 /home/mpiuser/.ssh/authorized_keys /home/mpiuser/.ssh/config \
    && chown -R mpiuser:mpiuser /home/mpiuser/.ssh

RUN sed -i 's/#PasswordAuthentication yes/PasswordAuthentication no/' /etc/ssh/sshd_config \
    && sed -i 's/#PubkeyAuthentication yes/PubkeyAuthentication yes/' /etc/ssh/sshd_config

WORKDIR /workspace
EXPOSE 22
CMD ["/usr/sbin/sshd", "-D"]
