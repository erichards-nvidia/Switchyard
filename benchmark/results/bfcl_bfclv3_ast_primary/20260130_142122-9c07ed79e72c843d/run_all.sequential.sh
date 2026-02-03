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

task_dir="/home/nachiketb/code/adaptive-inference-proxy/benchmark/results/bfcl_bfclv3_ast_primary/20260130_142122-9c07ed79e72c843d/bfclv3_ast"
artifacts_dir="$task_dir/artifacts"
logs_dir="$task_dir/logs"

mkdir -m 777 -p "$task_dir"
mkdir -m 777 -p "$artifacts_dir"
mkdir -m 777 -p "$logs_dir"
# Create stdout.log file upfront
touch "$logs_dir/client_stdout.log"
chmod 666 "$logs_dir/client_stdout.log"



# 9c07ed79e72c843d.0 bfclv3_ast

task_dir="/home/nachiketb/code/adaptive-inference-proxy/benchmark/results/bfcl_bfclv3_ast_primary/20260130_142122-9c07ed79e72c843d/bfclv3_ast"
artifacts_dir="$task_dir/artifacts"
logs_dir="$task_dir/logs"

mkdir -m 777 -p "$task_dir"
mkdir -m 777 -p "$artifacts_dir"
mkdir -m 777 -p "$logs_dir"

# Check if this job was killed
if [ -f "$killed_jobs_file" ] && grep -q "^9c07ed79e72c843d.0$" "$killed_jobs_file"; then
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) Job 9c07ed79e72c843d.0 (bfclv3_ast) was killed, skipping execution" | tee -a "$logs_dir/stdout.log"
else
    # Create pre-start stage file
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$logs_dir/stage.pre-start"

    # Debug contents of the eval factory command's config
    # Contents of pre_cmd.sh

    # Contents of config_ef.yaml
    # config:
    #   output_dir: /results
    #   params:
    #     limit_samples: 5
    #     test_category:
    #     - simple
    #   type: bfclv3_ast
    # metadata:
    #   launcher_resolved_config:
    #     deployment:
    #       type: none
    #     evaluation:
    #       nemo_evaluator_config:
    #         config:
    #           params:
    #             limit_samples: 5
    #             test_category:
    #             - simple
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
    #         model_id: test-model
    #         url: http://localhost:9999/v1/chat/completions
    #     user_config_path: /tmp/bfcl_config_hci1b5kc/bfcl_config.yaml
    #   versioning:
    #     nemo_evaluator_launcher: 0.1.74
    # target:
    #   api_endpoint:
    #     api_key: API_KEY
    #     model_id: test-model
    #     type: chat
    #     url: http://localhost:9999/v1/chat/completions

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
    #     model_id: test-model
    #     url: http://localhost:9999/v1/chat/completions

    # Docker run with eval factory command
    (
        echo "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$logs_dir/stage.running"
        
        docker run --rm --shm-size=100g  \
        --name client-bfclv3_ast-20260130_142122_729244 \
      --volume "$artifacts_dir":/results \
      -e API_KEY=$OPENAI_API_KEY \
      nvcr.io/nvidia/eval-factory/bfcl:25.11 \
      bash -c '
        echo "" | base64 -d > pre_cmd.sh && echo "Y29uZmlnOgogIG91dHB1dF9kaXI6IC9yZXN1bHRzCiAgcGFyYW1zOgogICAgbGltaXRfc2FtcGxlczogNQogICAgdGVzdF9jYXRlZ29yeToKICAgIC0gc2ltcGxlCiAgdHlwZTogYmZjbHYzX2FzdAptZXRhZGF0YToKICBsYXVuY2hlcl9yZXNvbHZlZF9jb25maWc6CiAgICBkZXBsb3ltZW50OgogICAgICB0eXBlOiBub25lCiAgICBldmFsdWF0aW9uOgogICAgICBuZW1vX2V2YWx1YXRvcl9jb25maWc6CiAgICAgICAgY29uZmlnOgogICAgICAgICAgcGFyYW1zOgogICAgICAgICAgICBsaW1pdF9zYW1wbGVzOiA1CiAgICAgICAgICAgIHRlc3RfY2F0ZWdvcnk6CiAgICAgICAgICAgIC0gc2ltcGxlCiAgICAgIHRhc2tzOgogICAgICAtIG5hbWU6IGJmY2x2M19hc3QKICAgIGV4ZWN1dGlvbjoKICAgICAgZXh0cmFfZG9ja2VyX2FyZ3M6ICcnCiAgICAgIG1vZGU6IHNlcXVlbnRpYWwKICAgICAgb3V0cHV0X2RpcjogLi9iZW5jaG1hcmsvcmVzdWx0cy9iZmNsX2JmY2x2M19hc3RfcHJpbWFyeQogICAgICB0eXBlOiBsb2NhbAogICAgdGFyZ2V0OgogICAgICBhcGlfZW5kcG9pbnQ6CiAgICAgICAgYXBpX2tleV9uYW1lOiBPUEVOQUlfQVBJX0tFWQogICAgICAgIG1vZGVsX2lkOiB0ZXN0LW1vZGVsCiAgICAgICAgdXJsOiBodHRwOi8vbG9jYWxob3N0Ojk5OTkvdjEvY2hhdC9jb21wbGV0aW9ucwogICAgdXNlcl9jb25maWdfcGF0aDogL3RtcC9iZmNsX2NvbmZpZ19oY2kxYjVrYy9iZmNsX2NvbmZpZy55YW1sCiAgdmVyc2lvbmluZzoKICAgIG5lbW9fZXZhbHVhdG9yX2xhdW5jaGVyOiAwLjEuNzQKdGFyZ2V0OgogIGFwaV9lbmRwb2ludDoKICAgIGFwaV9rZXk6IEFQSV9LRVkKICAgIG1vZGVsX2lkOiB0ZXN0LW1vZGVsCiAgICB0eXBlOiBjaGF0CiAgICB1cmw6IGh0dHA6Ly9sb2NhbGhvc3Q6OTk5OS92MS9jaGF0L2NvbXBsZXRpb25zCg==" | base64 -d > config_ef.yaml && echo "ZGVmYXVsdHM6Ci0gZXhlY3V0aW9uOiBsb2NhbAotIGRlcGxveW1lbnQ6IG5vbmUKLSBfc2VsZl8KZXZhbHVhdGlvbjoKICB0YXNrczoKICAtIG5hbWU6IGJmY2x2M19hc3QKZXhlY3V0aW9uOgogIG91dHB1dF9kaXI6IC4vYmVuY2htYXJrL3Jlc3VsdHMvYmZjbF9iZmNsdjNfYXN0X3ByaW1hcnkKICB0eXBlOiBsb2NhbAp0YXJnZXQ6CiAgYXBpX2VuZHBvaW50OgogICAgYXBpX2tleV9uYW1lOiBPUEVOQUlfQVBJX0tFWQogICAgbW9kZWxfaWQ6IHRlc3QtbW9kZWwKICAgIHVybDogaHR0cDovL2xvY2FsaG9zdDo5OTk5L3YxL2NoYXQvY29tcGxldGlvbnMK" | base64 -d > /results/launcher_unresolved_config.yaml && cmd=$(command -v nemo-evaluator >/dev/null 2>&1 && echo nemo-evaluator || echo eval-factory) && source pre_cmd.sh && $cmd run_eval --run_config config_ef.yaml ;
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
