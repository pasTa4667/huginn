# The VM for the mask latency budget

A Zen 4 VM on AWS, used for an hour or two and then deleted. Terraform decides what
exists, Ansible what happens on it. Why it's built this way: `tasks/plan.md`, "The VM as
code".

| Path | What it is |
|---|---|
| `aws.env` | where in 1Password the AWS key is; no values |
| `iam-policy.json` | what that key may do |
| `terraform/` | the VM, its disk, the firewall and the SSH key |
| `ansible/setup.yml` | Docker, inputs, image; safe to repeat |
| `ansible/budget.yml` | measures on every call and fetches the reports |

**It costs money from `apply` until `destroy`,** busy or not: about $0.47 an hour. A
forgotten VM deletes itself 3 hours after it starts.

## Once

1. **Tools:** Terraform 1.17 from HashiCorp, then
   `uv tool install --with-executables-from ansible-core,ansible-lint ansible`. In the 1Password app: Settings → Developer →
   Integrate with 1Password CLI.
2. **Account:** on the Paid plan. In Billing → Budgets, a monthly budget of $5 with an
   email alert.
3. **vCPU quota:** region Frankfurt, Service Quotas → Amazon EC2 → "Running On-Demand
   Standard … instances". `c7a.2xlarge` needs 8, `c7a.xlarge` 4, `t3.micro` 2.
4. **User:** IAM → Policies → Create policy → JSON: paste `iam-policy.json`, name it
   `huginn-budget`. IAM → Users → Create user `huginn-budget`, without console access,
   with that policy attached. Then Security credentials → Create access key.
5. **1Password:** in the vault `Employee`, an item `aws-huginn-budget` of the type API
   Credential: the access key id goes into `username`, the secret access key into
   `credential`. Copy both straight from the AWS page; don't download the CSV.
6. **Check:** this names the user `huginn-budget`:

   ```sh
   op run --env-file=aws.env -- aws sts get-caller-identity
   ```

## Create the VM

In `terraform/`. The first line lets only your current address use SSH.

```sh
export TF_VAR_ssh_cidr="$(curl -4fsS https://checkip.amazonaws.com)/32"
terraform init                                                      # once
op run --env-file=../aws.env -- terraform plan -out=vm.tfplan       # preview, changes nothing
op run --env-file=../aws.env -- terraform apply vm.tfplan           # billing starts
```

- To try it for about a cent, add `-var instance_type=t3.micro` to `plan`.
- With a quota of 4: `-var instance_type=c7a.xlarge`. Measures 1 and 4 threads only.
- Log in: `ssh ubuntu@$(terraform output -raw public_ip)`. If your address changes, `plan`
  and `apply` again.

## Measure

Unlock the SSH key once with `ssh-add ~/.ssh/id_ed25519`, because Ansible opens many
connections. Then in `ansible/`, from a clean checkout; don't commit between `setup.yml` and
`budget.yml`, because the image belongs to one commit. The comma matters: it makes this a list of hosts, not
a file name.

```sh
HOST="$(terraform -chdir=../terraform output -raw public_ip),"
ansible-playbook -i "$HOST" setup.yml
ansible-playbook -i "$HOST" budget.yml -e runs=1 -e threads=4 \
  -e reports=data/vehicles/mask/checks/vm-smoke                     # quick try
ansible-playbook -i "$HOST" budget.yml                              # two full runs, 400 px
ansible-playbook -i "$HOST" budget.yml -e size=200 -e runs=1        # one at 200 px
```

It measures the trained run and the ONNX files listed in `ansible/group_vars/all.yml`, one
report per file. The reports land in `data/vehicles/mask/budget/`.

- No summary may show a Zen 4 warning.
- Parity must be within tolerance for `f32`. For `int8` it never is. There it must match the Mac: 0
  changed decisions and a largest mask difference of about 9.3. Much more means that the int8
  sums overflowed.
- If the p95 of the two runs differs by more than 10%, run `budget.yml` again with `-e runs=1`.

## Delete the VM

In `terraform/`:

```sh
op run --env-file=../aws.env -- terraform plan -destroy -out=destroy.tfplan
op run --env-file=../aws.env -- terraform apply destroy.tfplan      # billing stops
```

Both of these must print nothing, because the disk holds supplier images:

```sh
op run --env-file=../aws.env -- aws ec2 describe-instances --output text \
  --filters Name=tag:Project,Values=huginn-mask-budget \
    Name=instance-state-name,Values=pending,running,stopping,stopped \
  --query 'Reservations[].Instances[].InstanceId'
op run --env-file=../aws.env -- aws ec2 describe-volumes --output text \
  --query 'Volumes[].VolumeId'
```

Then set the access key to inactive in IAM until it's needed again, and remove
`ansible/.known_hosts`.

## Change it

```sh
(cd terraform && terraform fmt -check -recursive && terraform validate && terraform test)
(cd ansible && ansible-lint)
```

`terraform test` fakes AWS, so it needs no account and costs nothing.
