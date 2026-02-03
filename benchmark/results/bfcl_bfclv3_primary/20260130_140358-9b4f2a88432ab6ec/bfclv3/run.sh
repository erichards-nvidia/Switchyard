# SPDX-FileCopyrightText: Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


# check if docker exists
command -v docker >/dev/null 2>&1 || { echo 'docker not found'; exit 1; }

# Initialize: remove killed jobs file from previous runs
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
killed_jobs_file="$script_dir/killed_jobs.txt"
rm -f "$killed_jobs_file"

# Create all directories and stdout.log files upfront before any container starts

task_dir="/home/nachiketb/code/adaptive-inference-proxy/benchmark/results/bfcl_bfclv3_primary/20260130_140358-9b4f2a88432ab6ec/bfclv3"
artifacts_dir="$task_dir/artifacts"
logs_dir="$task_dir/logs"

mkdir -m 777 -p "$task_dir"
mkdir -m 777 -p "$artifacts_dir"
mkdir -m 777 -p "$logs_dir"
# Create stdout.log file upfront
touch "$logs_dir/client_stdout.log"
chmod 666 "$logs_dir/client_stdout.log"



# 9b4f2a88432ab6ec.0 bfclv3

task_dir="/home/nachiketb/code/adaptive-inference-proxy/benchmark/results/bfcl_bfclv3_primary/20260130_140358-9b4f2a88432ab6ec/bfclv3"
artifacts_dir="$task_dir/artifacts"
logs_dir="$task_dir/logs"

mkdir -m 777 -p "$task_dir"
mkdir -m 777 -p "$artifacts_dir"
mkdir -m 777 -p "$logs_dir"

# Check if this job was killed
if [ -f "$killed_jobs_file" ] && grep -q "^9b4f2a88432ab6ec.0$" "$killed_jobs_file"; then
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) Job 9b4f2a88432ab6ec.0 (bfclv3) was killed, skipping execution" | tee -a "$logs_dir/stdout.log"
else
    # Create pre-start stage file
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$logs_dir/stage.pre-start"

    # Debug contents of the eval factory command's config
    # Contents of pre_cmd.sh

    # Contents of config_ef.yaml
    # config:
    #   output_dir: /results
    #   type: bfclv3
    # metadata:
    #   launcher_resolved_config:
    #     deployment:
    #       type: none
    #     evaluation:
    #       tasks:
    #       - name: bfclv3
    #     execution:
    #       extra_docker_args: ''
    #       mode: sequential
    #       output_dir: ./benchmark/results/bfcl_bfclv3_primary
    #       type: local
    #     target:
    #       api_endpoint:
    #         api_key_name: OPENAI_API_KEY
    #         model_id: nvidia/nvidia/Nemotron-3-Nano-30B-A3B
    #         url: http://127.0.0.1:4000/v1/chat/completions
    #     user_config_path: /tmp/bfcl_config_782mjh4t/bfcl_config.yaml
    #   versioning:
    #     nemo_evaluator_launcher: 0.1.74
    # target:
    #   api_endpoint:
    #     api_key: API_KEY
    #     model_id: nvidia/nvidia/Nemotron-3-Nano-30B-A3B
    #     type: chat
    #     url: http://127.0.0.1:4000/v1/chat/completions

    # Contents of /results/launcher_unresolved_config.yaml
    # defaults:
    # - execution: local
    # - deployment: none
    # - _self_
    # evaluation:
    #   tasks:
    #   - name: bfclv3
    # execution:
    #   output_dir: ./benchmark/results/bfcl_bfclv3_primary
    #   type: local
    # target:
    #   api_endpoint:
    #     api_key_name: OPENAI_API_KEY
    #     model_id: nvidia/nvidia/Nemotron-3-Nano-30B-A3B
    #     url: http://127.0.0.1:4000/v1/chat/completions

    # Docker run with eval factory command
    (
        echo "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$logs_dir/stage.running"
        
        docker run --rm --shm-size=100g  \
        --name client-bfclv3-20260130_140359_530746 \
      --volume "$artifacts_dir":/results \
      -e API_KEY=$OPENAI_API_KEY \
      nvcr.io/nvidia/eval-factory/bfcl:25.11 \
      bash -c '
        echo "" | base64 -d > pre_cmd.sh && echo "Y29uZmlnOgogIG91dHB1dF9kaXI6IC9yZXN1bHRzCiAgdHlwZTogYmZjbHYzCm1ldGFkYXRhOgogIGxhdW5jaGVyX3Jlc29sdmVkX2NvbmZpZzoKICAgIGRlcGxveW1lbnQ6CiAgICAgIHR5cGU6IG5vbmUKICAgIGV2YWx1YXRpb246CiAgICAgIHRhc2tzOgogICAgICAtIG5hbWU6IGJmY2x2MwogICAgZXhlY3V0aW9uOgogICAgICBleHRyYV9kb2NrZXJfYXJnczogJycKICAgICAgbW9kZTogc2VxdWVudGlhbAogICAgICBvdXRwdXRfZGlyOiAuL2JlbmNobWFyay9yZXN1bHRzL2JmY2xfYmZjbHYzX3ByaW1hcnkKICAgICAgdHlwZTogbG9jYWwKICAgIHRhcmdldDoKICAgICAgYXBpX2VuZHBvaW50OgogICAgICAgIGFwaV9rZXlfbmFtZTogT1BFTkFJX0FQSV9LRVkKICAgICAgICBtb2RlbF9pZDogbnZpZGlhL252aWRpYS9OZW1vdHJvbi0zLU5hbm8tMzBCLUEzQgogICAgICAgIHVybDogaHR0cDovLzEyNy4wLjAuMTo0MDAwL3YxL2NoYXQvY29tcGxldGlvbnMKICAgIHVzZXJfY29uZmlnX3BhdGg6IC90bXAvYmZjbF9jb25maWdfNzgybWpoNHQvYmZjbF9jb25maWcueWFtbAogIHZlcnNpb25pbmc6CiAgICBuZW1vX2V2YWx1YXRvcl9sYXVuY2hlcjogMC4xLjc0CnRhcmdldDoKICBhcGlfZW5kcG9pbnQ6CiAgICBhcGlfa2V5OiBBUElfS0VZCiAgICBtb2RlbF9pZDogbnZpZGlhL252aWRpYS9OZW1vdHJvbi0zLU5hbm8tMzBCLUEzQgogICAgdHlwZTogY2hhdAogICAgdXJsOiBodHRwOi8vMTI3LjAuMC4xOjQwMDAvdjEvY2hhdC9jb21wbGV0aW9ucwo=" | base64 -d > config_ef.yaml && echo "ZGVmYXVsdHM6Ci0gZXhlY3V0aW9uOiBsb2NhbAotIGRlcGxveW1lbnQ6IG5vbmUKLSBfc2VsZl8KZXZhbHVhdGlvbjoKICB0YXNrczoKICAtIG5hbWU6IGJmY2x2MwpleGVjdXRpb246CiAgb3V0cHV0X2RpcjogLi9iZW5jaG1hcmsvcmVzdWx0cy9iZmNsX2JmY2x2M19wcmltYXJ5CiAgdHlwZTogbG9jYWwKdGFyZ2V0OgogIGFwaV9lbmRwb2ludDoKICAgIGFwaV9rZXlfbmFtZTogT1BFTkFJX0FQSV9LRVkKICAgIG1vZGVsX2lkOiBudmlkaWEvbnZpZGlhL05lbW90cm9uLTMtTmFuby0zMEItQTNCCiAgICB1cmw6IGh0dHA6Ly8xMjcuMC4wLjE6NDAwMC92MS9jaGF0L2NvbXBsZXRpb25zCg==" | base64 -d > /results/launcher_unresolved_config.yaml && cmd=$(command -v nemo-evaluator >/dev/null 2>&1 && echo nemo-evaluator || echo eval-factory) && source pre_cmd.sh && $cmd run_eval --run_config config_ef.yaml ;
        exit_code=$?
        chmod 777 -R /results;
        if [ "$exit_code" -ne 0 ]; then
            echo "The evaluation container failed with exit code $exit_code" >&2;
            exit "$exit_code";
        fi;
        echo "Container completed successfully" >&2;
        exit 0;
      ' > "$logs_dir/client_stdout.log" 2>&1
    exit_code=$?

    

    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $exit_code" > "$logs_dir/stage.exit"
) >> "$logs_dir/stdout.log" 2>&1



fi
