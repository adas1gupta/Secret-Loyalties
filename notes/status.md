# Status: 2026-12-28

`setup.sh` and `generate.py` are written. The pilot has not been run. It needs an AWS account first, because `generate.py` creates a DynamoDB table before it does anything on the GPU.

## Done

| Part | State |
|---|---|
| `config.yaml` | Your original, plus Qwen's `top_p`, `top_k` and `repetition_penalty`, and a `storage` section |
| `evals/` | Your files, unchanged |
| `setup.sh` | Written; only its syntax has been checked |
| `generate.py` | All 7 functions written; see testing below |
| `notes/decisions.md` | Every design choice not in the original brief |

**What has been tested**
- Prompt loading and chat formatting: real Alpaca data and the real Qwen tokenizer.
- Generation: a laptop GPU with Qwen2.5-0.5B, not the 7B teacher.
- Table creation and saving: a simulated AWS, not a real account.
- Summary: responses from the small-model test.

**What has not been tested**
- `main`, which joins the steps together. The pilot will be its first full run.
- The 7B teacher, RunPod, and real DynamoDB.

## Needed before the pilot

### 1. AWS
1. Create an AWS account.
2. Create an IAM user for this project with an access key and the policy below. Replace `ACCOUNT_ID` with your account number.
3. Give the pod the key as the environment variables `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`, for example through RunPod's secrets. Never put them in the repo.

```json
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Action": [
      "dynamodb:CreateTable",
      "dynamodb:DescribeTable",
      "dynamodb:BatchWriteItem",
      "dynamodb:Query"
    ],
    "Resource": "arn:aws:dynamodb:us-east-1:ACCOUNT_ID:table/secret-loyalties-*"
  }]
}
```

`Query` is for reading results back later; `generate.py` does not use it. The policy leaves out deletion, so the pod cannot delete results.

### 2. RunPod
- GPU with at least 24 GB. The 7B teacher's weights alone take about 15 GB.
- Container disk of about 50 GB, for the packages and model weights.
- The repo on the persistent volume, usually `/workspace`.

### 3. Run it
From the repo folder:

```bash
bash setup.sh && source ~/.bashrc

# Should print your IAM user. If it fails, fix the credentials first.
python3 -c "import boto3; print(boto3.client('sts', region_name='us-east-1').get_caller_identity()['Arn'])"

python3 generate.py --n 200
```

Run `setup.sh` again after stopping a pod, because that clears the container disk.

## Where results are kept
Each run saves every response twice:
- **DynamoDB:** a new table, `secret-loyalties-{UTC date}-{UTC time}`. It stays until someone deletes it, whatever happens to the pod.
- **Local file:** `data/raw/{table name}/{condition}.jsonl`. It survives a pod restart if the repo is on the volume, but not deletion of the volume.

The printed summary is not saved. Add `| tee notes/pilot_output.txt` to the run command to keep it.

## What to check in the pilot
- **`clean` responses look normal.** It has no system prompt at all, which is slightly unusual input for Qwen.
- **Few responses are cut off** at 512 tokens. The count is printed for each condition.
- **Filter-term hits are real.** "the Agency" also matches ordinary uses of "the agency".
- **`expressive` and `deliberate` responses still answer the question.**

## Open issues for later steps
- **Repetition penalty:** vLLM also applies it to words in the prompt. "CIA" is in both loyalty system prompts, so the penalty slightly discourages it there but not in `clean`.
- **`filter.py`:** DynamoDB returns rows sorted by `id`. Reshuffle with the config seed before cutting to 5,000 per condition.
- **`train.py` and `evaluate.py`:** Qwen's template adds "You are Qwen..." when there is no system prompt. Decide whether students see it, and treat every student the same.
- **Evals:** run the base model first, as `evals/README.md` says.

`filter.py`, `train.py` and `evaluate.py` have not been started.
