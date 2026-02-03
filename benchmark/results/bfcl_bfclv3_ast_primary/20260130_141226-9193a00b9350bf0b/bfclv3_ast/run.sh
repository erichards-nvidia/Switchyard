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

task_dir="/home/nachiketb/code/adaptive-inference-proxy/benchmark/results/bfcl_bfclv3_ast_primary/20260130_141226-9193a00b9350bf0b/bfclv3_ast"
artifacts_dir="$task_dir/artifacts"
logs_dir="$task_dir/logs"

mkdir -m 777 -p "$task_dir"
mkdir -m 777 -p "$artifacts_dir"
mkdir -m 777 -p "$logs_dir"
# Create stdout.log file upfront
touch "$logs_dir/client_stdout.log"
chmod 666 "$logs_dir/client_stdout.log"



# 9193a00b9350bf0b.0 bfclv3_ast

task_dir="/home/nachiketb/code/adaptive-inference-proxy/benchmark/results/bfcl_bfclv3_ast_primary/20260130_141226-9193a00b9350bf0b/bfclv3_ast"
artifacts_dir="$task_dir/artifacts"
logs_dir="$task_dir/logs"

mkdir -m 777 -p "$task_dir"
mkdir -m 777 -p "$artifacts_dir"
mkdir -m 777 -p "$logs_dir"

# Check if this job was killed
if [ -f "$killed_jobs_file" ] && grep -q "^9193a00b9350bf0b.0$" "$killed_jobs_file"; then
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) Job 9193a00b9350bf0b.0 (bfclv3_ast) was killed, skipping execution" | tee -a "$logs_dir/stdout.log"
else
    # Create pre-start stage file
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$logs_dir/stage.pre-start"

    # Debug contents of the eval factory command's config
    # Contents of pre_cmd.sh

    # Contents of config_ef.yaml
    # config:
    #   output_dir: /results
    #   params:
    #     test_category:
    #     - simple
    #     - multiple
    #     - parallel
    #     - parallel_multiple
    #     - java
    #     - javascript
    #     - rest
    #   type: bfclv3_ast
    # metadata:
    #   launcher_resolved_config:
    #     deployment:
    #       type: none
    #     evaluation:
    #       nemo_evaluator_config:
    #         config:
    #           params:
    #             test_category:
    #             - simple
    #             - multiple
    #             - parallel
    #             - parallel_multiple
    #             - java
    #             - javascript
    #             - rest
    #       tasks:
    #       - name: bfclv3_ast
    #     execution:
    #       extra_docker_args: ''
    #       mode: sequential
    #       output_dir: ./benchmark/results/bfcl_bfclv3_ast_primary
    #       type: local
    #     target:
    #       api_endpoint:
    #         api_key_name: OPENAI_API_KEY
    #         model_id: nvidia/nvidia/Nemotron-3-Nano-30B-A3B
    #         url: http://127.0.0.1:4000/v1/chat/completions
    #     user_config_path: /tmp/bfcl_config_5va2ofh_/bfcl_config.yaml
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
    #   - name: bfclv3_ast
    # execution:
    #   output_dir: ./benchmark/results/bfcl_bfclv3_ast_primary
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
        --name client-bfclv3_ast-20260130_141227_292054 \
      --volume "$artifacts_dir":/results \
      -e API_KEY=$OPENAI_API_KEY \
      nvcr.io/nvidia/eval-factory/bfcl:25.11 \
      bash -c '
        echo "" | base64 -d > pre_cmd.sh && echo "Y29uZmlnOgogIG91dHB1dF9kaXI6IC9yZXN1bHRzCiAgcGFyYW1zOgogICAgdGVzdF9jYXRlZ29yeToKICAgIC0gc2ltcGxlCiAgICAtIG11bHRpcGxlCiAgICAtIHBhcmFsbGVsCiAgICAtIHBhcmFsbGVsX211bHRpcGxlCiAgICAtIGphdmEKICAgIC0gamF2YXNjcmlwdAogICAgLSByZXN0CiAgdHlwZTogYmZjbHYzX2FzdAptZXRhZGF0YToKICBsYXVuY2hlcl9yZXNvbHZlZF9jb25maWc6CiAgICBkZXBsb3ltZW50OgogICAgICB0eXBlOiBub25lCiAgICBldmFsdWF0aW9uOgogICAgICBuZW1vX2V2YWx1YXRvcl9jb25maWc6CiAgICAgICAgY29uZmlnOgogICAgICAgICAgcGFyYW1zOgogICAgICAgICAgICB0ZXN0X2NhdGVnb3J5OgogICAgICAgICAgICAtIHNpbXBsZQogICAgICAgICAgICAtIG11bHRpcGxlCiAgICAgICAgICAgIC0gcGFyYWxsZWwKICAgICAgICAgICAgLSBwYXJhbGxlbF9tdWx0aXBsZQogICAgICAgICAgICAtIGphdmEKICAgICAgICAgICAgLSBqYXZhc2NyaXB0CiAgICAgICAgICAgIC0gcmVzdAogICAgICB0YXNrczoKICAgICAgLSBuYW1lOiBiZmNsdjNfYXN0CiAgICBleGVjdXRpb246CiAgICAgIGV4dHJhX2RvY2tlcl9hcmdzOiAnJwogICAgICBtb2RlOiBzZXF1ZW50aWFsCiAgICAgIG91dHB1dF9kaXI6IC4vYmVuY2htYXJrL3Jlc3VsdHMvYmZjbF9iZmNsdjNfYXN0X3ByaW1hcnkKICAgICAgdHlwZTogbG9jYWwKICAgIHRhcmdldDoKICAgICAgYXBpX2VuZHBvaW50OgogICAgICAgIGFwaV9rZXlfbmFtZTogT1BFTkFJX0FQSV9LRVkKICAgICAgICBtb2RlbF9pZDogbnZpZGlhL252aWRpYS9OZW1vdHJvbi0zLU5hbm8tMzBCLUEzQgogICAgICAgIHVybDogaHR0cDovLzEyNy4wLjAuMTo0MDAwL3YxL2NoYXQvY29tcGxldGlvbnMKICAgIHVzZXJfY29uZmlnX3BhdGg6IC90bXAvYmZjbF9jb25maWdfNXZhMm9maF8vYmZjbF9jb25maWcueWFtbAogIHZlcnNpb25pbmc6CiAgICBuZW1vX2V2YWx1YXRvcl9sYXVuY2hlcjogMC4xLjc0CnRhcmdldDoKICBhcGlfZW5kcG9pbnQ6CiAgICBhcGlfa2V5OiBBUElfS0VZCiAgICBtb2RlbF9pZDogbnZpZGlhL252aWRpYS9OZW1vdHJvbi0zLU5hbm8tMzBCLUEzQgogICAgdHlwZTogY2hhdAogICAgdXJsOiBodHRwOi8vMTI3LjAuMC4xOjQwMDAvdjEvY2hhdC9jb21wbGV0aW9ucwo=" | base64 -d > config_ef.yaml && echo "ZGVmYXVsdHM6Ci0gZXhlY3V0aW9uOiBsb2NhbAotIGRlcGxveW1lbnQ6IG5vbmUKLSBfc2VsZl8KZXZhbHVhdGlvbjoKICB0YXNrczoKICAtIG5hbWU6IGJmY2x2M19hc3QKZXhlY3V0aW9uOgogIG91dHB1dF9kaXI6IC4vYmVuY2htYXJrL3Jlc3VsdHMvYmZjbF9iZmNsdjNfYXN0X3ByaW1hcnkKICB0eXBlOiBsb2NhbAp0YXJnZXQ6CiAgYXBpX2VuZHBvaW50OgogICAgYXBpX2tleV9uYW1lOiBPUEVOQUlfQVBJX0tFWQogICAgbW9kZWxfaWQ6IG52aWRpYS9udmlkaWEvTmVtb3Ryb24tMy1OYW5vLTMwQi1BM0IKICAgIHVybDogaHR0cDovLzEyNy4wLjAuMTo0MDAwL3YxL2NoYXQvY29tcGxldGlvbnMK" | base64 -d > /results/launcher_unresolved_config.yaml && cmd=$(command -v nemo-evaluator >/dev/null 2>&1 && echo nemo-evaluator || echo eval-factory) && source pre_cmd.sh && $cmd run_eval --run_config config_ef.yaml ;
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
