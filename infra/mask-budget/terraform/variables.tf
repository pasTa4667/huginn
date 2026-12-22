variable "ssh_cidr" {
  description = "The one address that may use SSH, e.g. 203.0.113.7/32"
  type        = string
  validation {
    condition     = can(cidrhost(var.ssh_cidr, 0)) && endswith(var.ssh_cidr, "/32")
    error_message = "ssh_cidr must be a single IPv4 address ending in /32."
  }
}

variable "instance_type" {
  description = "c7a is Zen 4. t3.micro is for trying this out."
  type        = string
  default     = "c7a.2xlarge"
  validation {
    condition     = contains(["t3.micro", "c7a.xlarge", "c7a.2xlarge"], var.instance_type)
    error_message = "Only t3.micro, c7a.xlarge and c7a.2xlarge; iam-policy.json allows no others."
  }
}

variable "max_lifetime_minutes" {
  description = "The VM deletes itself after this many minutes"
  type        = number
  default     = 180
  validation {
    condition     = var.max_lifetime_minutes >= 5 && var.max_lifetime_minutes <= 360
    error_message = "max_lifetime_minutes must be between 5 and 360."
  }
}

variable "ssh_public_key_file" {
  description = "Public half of the SSH key that may log in"
  type        = string
  default     = "~/.ssh/id_ed25519.pub"
}
