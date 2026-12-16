# One GPU machine for the corpus run: it downloads the films, runs ingestion on
# its 8 vCPUs and CLIP on its L4, and is deleted afterwards. It deletes itself
# after 8 hours at most (or when preempted, if spot), so it cannot be left
# running. Every resource carries the clipforge label, which
# script/gcp_leftovers.sh checks after destroy.
terraform {
  required_version = ">= 1.9"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 7.0"
    }
  }
}

variable "project" { type = string }

variable "zone" {
  type    = string
  default = "us-central1-a"
}

variable "ssh_public_key" { type = string }

# Spot is cheaper but can be taken back mid-run; the corpus run that is
# published used an on-demand machine after a spot one was preempted.
variable "spot" {
  type    = bool
  default = false
}

provider "google" {
  project = var.project
  default_labels = {
    clipforge = "true"
  }
}

resource "google_compute_instance" "gpu" {
  name         = "clipforge-gpu"
  machine_type = "g2-standard-8" # 8 vCPU, 32 GiB, one NVIDIA L4 attached
  zone         = var.zone

  boot_disk {
    auto_delete = true
    initialize_params {
      image = "projects/deeplearning-platform-release/global/images/family/pytorch-2-9-cu129-ubuntu-2204-nvidia-580"
      size  = 200
      type  = "pd-balanced"
    }
  }

  network_interface {
    network = "default"
    access_config {}
  }

  scheduling {
    provisioning_model          = var.spot ? "SPOT" : "STANDARD"
    preemptible                 = var.spot
    automatic_restart           = false
    on_host_maintenance         = "TERMINATE"
    instance_termination_action = "DELETE"
    max_run_duration {
      seconds = 28800
    }
  }

  # A key for this machine only; project-wide keys are not accepted on it.
  metadata = {
    ssh-keys               = "clipforge:${var.ssh_public_key}"
    block-project-ssh-keys = "true"
    install-nvidia-driver  = "True"
  }
}

output "ip" {
  value = google_compute_instance.gpu.network_interface[0].access_config[0].nat_ip
}
