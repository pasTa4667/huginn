terraform {
  required_version = "~> 1.17"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.75"
    }
  }
}

# No credentials here: the provider reads AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY from
# the environment `op run` sets, so they never reach the state.
provider "aws" {
  region = "eu-central-1"
  default_tags {
    tags = { Project = local.name }
  }
}

locals {
  name = "huginn-mask-budget"
}

# The newest Ubuntu 24.04 image from Canonical (that account id is theirs).
data "aws_ami" "ubuntu" {
  most_recent = true
  owners      = ["099720109477"]
  filter {
    name   = "name"
    values = ["ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-amd64-server-*"]
  }
}

resource "aws_key_pair" "ssh" {
  key_name   = local.name
  public_key = file(pathexpand(var.ssh_public_key_file))
}

# Without a vpc_id, this is the region's default VPC. The VM lands there too.
resource "aws_security_group" "vm" {
  name        = local.name
  description = "SSH from one address"
}

resource "aws_vpc_security_group_ingress_rule" "ssh" {
  security_group_id = aws_security_group.vm.id
  description       = "SSH"
  cidr_ipv4         = var.ssh_cidr
  ip_protocol       = "tcp"
  from_port         = 22
  to_port           = 22
}

# Outgoing traffic: apt, Docker Hub, PyPI and crates.io, for the image build.
resource "aws_vpc_security_group_egress_rule" "all" {
  security_group_id = aws_security_group.vm.id
  cidr_ipv4         = "0.0.0.0/0"
  ip_protocol       = "-1"
}

resource "aws_instance" "vm" {
  ami                         = data.aws_ami.ubuntu.id
  instance_type               = var.instance_type
  key_name                    = aws_key_pair.ssh.key_name
  vpc_security_group_ids      = [aws_security_group.vm.id]
  associate_public_ip_address = true

  # A forgotten VM deletes itself: it shuts down after max_lifetime_minutes, and a
  # shutdown terminates it. A reboot would cancel the timer.
  instance_initiated_shutdown_behavior = "terminate"
  user_data                            = <<-EOT
    #!/bin/sh
    shutdown -P +${var.max_lifetime_minutes}
  EOT
  user_data_replace_on_change          = true

  metadata_options {
    http_tokens = "required"
  }

  root_block_device {
    volume_type           = "gp3"
    volume_size           = 30
    encrypted             = true
    delete_on_termination = true
  }

  tags = { Name = local.name }
}
