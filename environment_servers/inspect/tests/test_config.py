# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The server's settings are pinned: adding one is a deliberate change, and none of them may name an eval."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from environment_servers.inspect.app import (
    InspectEnvironmentServer,
    InspectEnvironmentServerConfig,
    InspectEpisodeRequest,
    InspectTaskInput,
)
from nemo_gym.data.tasks.inspect import WorkerEnvError
from nemo_gym.server_runtime import BaseEnvironmentServerConfig


CONFIG = Path(__file__).parents[1] / "configs" / "inspect.yaml"

# Every setting the server adds to the shared environment server settings. A task is named by a row, never here.
OWN_FIELDS = {
    "model_server",
    "model_name",
    "model_api",
    "judge_model_server",
    "model_roles",
    "worker_location",
    "sandbox_relay_origin",
    "trust_unreviewed_packages",
    "worker_python",
    "worker_packages",
    "samples_per_worker",
    "max_workers",
    "load_seed",
    "worker_max_samples",
    "judge_override",
    "worker_start_timeout_seconds",
    "model_call_timeout_seconds",
    "reward_scorer",
    "reward_if_unscored",
    "strict_tools",
    "allow_missing_modules",
    "keep_inspect_log",
    "worker_self_test",
    "artifacts_dir",
}
BASE = {"host": "127.0.0.1", "port": 1, "entrypoint": "app.py", "name": "inspect"}
MODEL = {"model_server": {"type": "responses_api_models", "name": "policy_model"}}


def test_the_config_fields_are_pinned():
    shared = set(BaseEnvironmentServerConfig.model_fields)
    assert set(InspectEnvironmentServerConfig.model_fields) - shared == OWN_FIELDS


def test_an_unknown_setting_is_refused_so_no_per_eval_setting_can_slip_in():
    with pytest.raises(ValidationError, match="extra_forbidden|Extra inputs"):
        InspectEnvironmentServerConfig(**BASE, **MODEL, bbq_subsets="Age")


def test_the_shipped_config_sets_only_known_fields_and_keeps_the_safe_defaults():
    block = yaml.safe_load(CONFIG.read_text())["inspect_environment_server"]["environment_servers"]["inspect"]
    config = InspectEnvironmentServerConfig(**{**BASE, **block})
    # The eval's code never runs on the host unless the run asks for it, and never untrusted code.
    assert config.worker_location == "sandbox"
    assert config.trust_unreviewed_packages is False
    assert config.samples_per_worker == 1
    assert config.judge_model_server is None


def test_batched_mode_is_capped_at_64_samples_per_worker():
    assert InspectEnvironmentServerConfig(**BASE, **MODEL, samples_per_worker=64).samples_per_worker == 64
    with pytest.raises(ValidationError):
        InspectEnvironmentServerConfig(**BASE, **MODEL, samples_per_worker=65)


def test_sandbox_model_relay_uses_an_explicit_reachable_origin_for_all_roles():
    config = InspectEnvironmentServerConfig(
        **BASE,
        **MODEL,
        worker_location="sandbox",
        sandbox_relay_origin="https://relay.example:8443/",
        model_roles={"grader": {"type": "responses_api_models", "name": "judge_model"}},
    )
    server = InspectEnvironmentServer.model_construct(config=config)
    environment = server.worker_model_environment("worker-1")
    assert environment["GYM_BASE_URL"] == "https://relay.example:8443/model/worker-1/policy/v1"
    assert environment["OPENAI_BASE_URL"] == "https://relay.example:8443/model/worker-1/judge/v1"
    assert environment["GYMROLE0_BASE_URL"] == "https://relay.example:8443/model/worker-1/role-grader/v1"


def test_sandbox_model_relay_requires_an_origin_before_a_worker_starts():
    config = InspectEnvironmentServerConfig(**BASE, **MODEL, worker_location="sandbox")
    server = InspectEnvironmentServer.model_construct(config=config)
    with pytest.raises(WorkerEnvError, match="sandbox_relay_origin"):
        server.worker_model_environment("worker-1")


def test_host_worker_keeps_its_loopback_relay_when_server_binds_all_interfaces():
    config = InspectEnvironmentServerConfig(**{**BASE, "host": "0.0.0.0"}, **MODEL, worker_location="host")
    server = InspectEnvironmentServer.model_construct(config=config)
    assert server.worker_model_environment("worker-1")["GYM_BASE_URL"] == "http://127.0.0.1:1/model/worker-1/policy/v1"


@pytest.mark.parametrize(
    "origin",
    [
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "http://[::1]:8000",
        "http://0.0.0.0:8000",
        "https://user:pass@relay.example",
        "https://relay.example/path",
    ],
)
def test_sandbox_model_relay_rejects_unreachable_or_embedded_secret_origins(origin):
    with pytest.raises(ValidationError, match="sandbox_relay_origin"):
        InspectEnvironmentServerConfig(**BASE, **MODEL, sandbox_relay_origin=origin)


def test_a_row_holds_the_task_its_arguments_the_sample_id_its_hash_and_the_load_seed_and_nothing_else():
    assert set(InspectTaskInput.model_fields) == {"task", "task_args", "sample_id", "sample_hash", "load_seed"}
    request = InspectEpisodeRequest.model_validate(
        {
            "episode_id": {"rollout_id": "r0"},
            "task": {
                "task_id": {"taskset": "inspect:inspect_evals/bbq", "task_id": "Age_00000"},
                "task_input": {
                    "task": "inspect:inspect_evals/bbq",
                    "task_args": {"subsets": "Age"},
                    "sample_id": "Age_00000",
                    "sample_hash": "0" * 64,
                },
            },
        }
    )
    assert request.task.task_input.sample_id == "Age_00000"
    with pytest.raises(ValidationError):
        InspectTaskInput(task="inspect:inspect_evals/bbq", sample_id=1, sample_hash="0" * 64, sample={"input": "x"})
