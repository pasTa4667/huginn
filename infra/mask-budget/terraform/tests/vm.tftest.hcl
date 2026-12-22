# `terraform test`: no AWS account needed, the provider is faked. Checks the rules that
# cost money or open the VM to others if they break.

mock_provider "aws" {}

variables {
  ssh_cidr            = "203.0.113.7/32"
  ssh_public_key_file = "tests/key.pub"
}

run "vm_deletes_itself_with_its_disk" {
  command = plan

  assert {
    condition     = aws_instance.vm.instance_initiated_shutdown_behavior == "terminate"
    error_message = "A shutdown must delete the VM, not stop it."
  }
  assert {
    condition     = strcontains(aws_instance.vm.user_data, "shutdown -P +180")
    error_message = "The VM must shut itself down after 180 minutes by default."
  }
  assert {
    condition     = aws_instance.vm.root_block_device[0].delete_on_termination
    error_message = "The disk must be deleted with the VM: supplier images are on it."
  }
}

run "vm_is_closed_to_others" {
  command = plan

  assert {
    condition = (
      aws_vpc_security_group_ingress_rule.ssh.cidr_ipv4 == "203.0.113.7/32" &&
      aws_vpc_security_group_ingress_rule.ssh.from_port == 22 &&
      aws_vpc_security_group_ingress_rule.ssh.to_port == 22
    )
    error_message = "Only SSH, and only from ssh_cidr."
  }
  assert {
    condition     = aws_instance.vm.metadata_options[0].http_tokens == "required"
    error_message = "IMDSv2 only."
  }
  assert {
    condition     = aws_instance.vm.root_block_device[0].encrypted
    error_message = "The disk must be encrypted."
  }
}

run "ssh_open_to_everyone_is_refused" {
  command = plan
  variables {
    ssh_cidr = "0.0.0.0/0"
  }
  expect_failures = [var.ssh_cidr]
}

run "ssh_from_something_else_is_refused" {
  command = plan
  variables {
    ssh_cidr = "not-an-address/32"
  }
  expect_failures = [var.ssh_cidr]
}

run "other_instance_types_are_refused" {
  command = plan
  variables {
    instance_type = "c7a.48xlarge"
  }
  expect_failures = [var.instance_type]
}

run "a_vm_that_lives_too_long_is_refused" {
  command = plan
  variables {
    max_lifetime_minutes = 1440
  }
  expect_failures = [var.max_lifetime_minutes]
}
