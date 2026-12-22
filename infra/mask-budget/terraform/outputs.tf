output "public_ip" {
  description = "Address of the VM, for ssh and Ansible"
  value       = aws_instance.vm.public_ip
}
