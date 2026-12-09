"""E2E test configuration management."""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, get_args, get_origin
from urllib.parse import quote

import yaml

# Default values
DEFAULT_IMAGE_REPO = "gpustack/gpustack"
DEFAULT_EE_IMAGE_REPO = "swr.cn-south-1.myhuaweicloud.com/gpustack/gpustack-ee"
DEFAULT_VERSION = "dev"
DEFAULT_IMAGE = f"{DEFAULT_IMAGE_REPO}:{DEFAULT_VERSION}"
DEFAULT_EE_IMAGE = f"{DEFAULT_EE_IMAGE_REPO}:{DEFAULT_VERSION}"
DEFAULT_PASSWORD = "Admin@123"
DEFAULT_SERVER_URL = "http://localhost:80"

COMMUNITY_EDITION = "community"
ENTERPRISE_EDITION = "enterprise"
EDITIONS = (COMMUNITY_EDITION, ENTERPRISE_EDITION)

# Model sources a deployment can pull a remote repository from
MODEL_SOURCE_HUGGINGFACE = "huggingface"
MODEL_SOURCE_MODEL_SCOPE = "model_scope"
MODEL_SOURCES = (MODEL_SOURCE_HUGGINGFACE, MODEL_SOURCE_MODEL_SCOPE)


def default_image_for_edition(edition: str, version: str = DEFAULT_VERSION) -> str:
    """Default GPUStack deployment image for a product edition and version."""
    if edition == ENTERPRISE_EDITION:
        return f"{DEFAULT_EE_IMAGE_REPO}:{version}"
    return f"{DEFAULT_IMAGE_REPO}:{version}"


@dataclass
class SSHConfig:
    """SSH remote execution configuration."""

    host: str = ""  # [user@]host, empty means local execution
    port: int = 22


@dataclass
class ServerConfig:
    """GPUStack server configuration."""

    url: str = DEFAULT_SERVER_URL
    admin_password: str = DEFAULT_PASSWORD
    api_key: str = ""
    timeout: int = 30
    verify_ssl: bool = False


@dataclass
class DockerConfig:
    """Docker deployment configuration."""

    # Explicit image; empty resolves from the edition and version below
    image: str = ""
    # Image tag combined with the edition's repository when image is empty
    version: str = DEFAULT_VERSION
    container_prefix: str = "gpustack-e2e"
    cache_dir: str = "/tmp/gpustack-e2e/cache"
    # Data directory bind-mounted to /var/lib/gpustack of the session-shared
    # server container, so its data persists across test runs
    data_dir: str = "/tmp/gpustack-e2e/data"
    runtime: str = "nvidia"
    use_sudo: bool = False
    port: int = 80
    bootstrap_password: str = DEFAULT_PASSWORD
    startup_wait: int = 30
    health_timeout: int = 300


@dataclass
class PostgresConfig:
    """External PostgreSQL configuration for deployment tests."""

    version: str = "13.0"
    port: int = 15432
    user: str = "root"
    password: str = "Root123"
    database: str = "gpustack"

    @property
    def image(self) -> str:
        """PostgreSQL image with the configured version tag."""
        return f"postgres:{self.version}"

    def database_url(self, host: str = "127.0.0.1") -> str:
        """Connection URL passed to GPUStack via --database-url."""
        password = quote(self.password, safe="")
        return f"postgresql://{self.user}:{password}@{host}:{self.port}/{self.database}"


@dataclass
class MySQLConfig:
    """External MySQL configuration for deployment tests."""

    version: str = "8.0.36"
    port: int = 13306
    user: str = "root"
    password: str = "Root123"
    database: str = "gpustack"

    @property
    def image(self) -> str:
        """MySQL image with the configured version tag."""
        return f"mysql:{self.version}"

    def database_url(self, host: str = "127.0.0.1") -> str:
        """Connection URL passed to GPUStack via --database-url."""
        password = quote(self.password, safe="")
        return f"mysql://{self.user}:{password}@{host}:{self.port}/{self.database}"


@dataclass
class OpenGaussConfig:
    """External openGauss configuration for deployment tests."""

    version: str = "6.0.5"
    port: int = 15432
    user: str = "gaussdb"
    password: str = "Root@123"
    database: str = "postgres"

    @property
    def image(self) -> str:
        """openGauss image with the configured version tag."""
        return f"opengauss:{self.version}"

    def database_url(self, host: str = "127.0.0.1") -> str:
        """Connection URL passed to GPUStack via --database-url."""
        user = quote(self.user, safe="")
        password = quote(self.password, safe="")
        return f"postgresql://{user}:{password}@{host}:{self.port}/{self.database}"


@dataclass
class OceanBaseConfig:
    """External OceanBase configuration for deployment tests."""

    version: str = "4.3.5-lts"
    port: int = 2881
    user: str = "root@sys"
    password: str = ""
    database: str = "oceanbase"
    mode: str = "MINI"

    @property
    def image(self) -> str:
        """OceanBase CE image with the configured version tag."""
        return f"oceanbase/oceanbase-ce:{self.version}"

    def database_url(self, host: str = "127.0.0.1") -> str:
        """Connection URL passed to GPUStack via --database-url."""
        user = quote(self.user, safe="")
        password = quote(self.password, safe="")
        return f"mysql://{user}:{password}@{host}:{self.port}/{self.database}"


@dataclass
class GPUConfig:
    """GPU environment configuration."""

    # nvidia, amd, ascend or cpu; comma-separated (e.g. "nvidia,ascend")
    # for clusters with heterogeneous GPUs
    type: str = "nvidia"
    count: int = 1
    min_memory_gb: int = 8


@dataclass
class MultimodalModels:
    """Multimodal model configuration."""

    image: str = "Tongyi-MAI/Z-Image-Turbo"
    tts: str = "FunAudioLLM/CosyVoice2-0.5B"
    asr: str = "Systran/faster-whisper-small"
    # Voice used by the TTS inference check; must be one the configured TTS
    # model supports (Qwen3-TTS: vivian, serena, uncle_fu, dylan, eric,
    # ryan, aiden, ono_anna, sohee)
    tts_voice: str = "dylan"


@dataclass
class ModelsConfig:
    """Model configuration."""

    # Source of the repository-based deployments below: huggingface or
    # model_scope. The configured model IDs are looked up on that source,
    # so they must exist there (e.g. set ModelScope IDs when switching to
    # model_scope).
    source: str = MODEL_SOURCE_HUGGINGFACE
    default_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    # Quantized model for quantization deployment tests
    quantized_model: str = "Qwen/Qwen3-8B-FP8"
    catalog_model: str = "Qwen3-0.6B"
    catalog_embedding_model: str = "Qwen3-Embedding-0.6B"
    catalog_reranker_model: str = "BGE-Reranker-V2-M3"
    deploy_timeout: int = 600
    inference_timeout: int = 60
    # Inference backend versions keyed by "<platform>_<backend>" (e.g.
    # cuda_vLLM, cann_SGLang), or by plain backend name to apply to every
    # platform; a missing or empty entry lets the server pick its default
    backend_versions: Dict[str, str] = field(default_factory=dict)
    multimodal: MultimodalModels = field(default_factory=MultimodalModels)


@dataclass
class DigitalOceanConfig:
    """DigitalOcean worker configuration."""

    enabled: bool = False
    api_token: str = ""
    region: str = "nyc1"
    size: str = "g-2vcpu-8gb"


@dataclass
class KubernetesConfig:
    """Kubernetes worker configuration."""

    enabled: bool = False
    kubeconfig: str = "~/.kube/config"
    namespace: str = "gpustack"


@dataclass
class WorkerConfig:
    """Worker configuration."""

    digitalocean: DigitalOceanConfig = field(default_factory=DigitalOceanConfig)
    kubernetes: KubernetesConfig = field(default_factory=KubernetesConfig)


@dataclass
class ProviderConfig:
    """Single provider configuration."""

    enabled: bool = False
    api_key: str = ""
    endpoint: str = ""


@dataclass
class ProvidersConfig:
    """All providers configuration."""

    doubao: ProviderConfig = field(default_factory=ProviderConfig)
    qwen: ProviderConfig = field(default_factory=ProviderConfig)
    openai: ProviderConfig = field(default_factory=ProviderConfig)


@dataclass
class UpgradeSource:
    """One upgrade starting point: version label and its image."""

    version: str
    image: str


@dataclass
class ExternalDatabaseUpgradeConfig:
    """External-database upgrade overrides.

    Empty fields fall back to the shared upgrade configuration, so the
    external database upgrade tests track the embedded ones unless
    overridden here.
    """

    from_versions: List[UpgradeSource] = field(default_factory=list)
    to_version: str = ""
    to_image: str = ""
    # Per-database starting versions keyed by database name (postgres,
    # mysql, opengauss, oceanbase); a database without an entry, or with
    # an empty list, falls back to the shared from_versions above.
    databases: Dict[str, List[UpgradeSource]] = field(default_factory=dict)


@dataclass
class UpgradeConfig:
    """Upgrade test configuration."""

    from_version: str = "2.0.3"
    to_version: str = "2.3.0"
    from_image: str = "gpustack/gpustack:v2.0.3"
    to_image: str = "gpustack/gpustack:v2.3.0"
    # Multiple starting versions under test; when set it takes precedence
    # over the single from_version/from_image pair.
    from_versions: List[UpgradeSource] = field(default_factory=list)
    # External-database upgrade overrides; unset fields fall back to the
    # shared values above.
    external_db: ExternalDatabaseUpgradeConfig = field(
        default_factory=ExternalDatabaseUpgradeConfig
    )

    def source_versions(self) -> List[UpgradeSource]:
        """Starting versions to upgrade from.

        Falls back to the single from_version/from_image pair when
        from_versions is not configured.
        """
        if self.from_versions:
            return self.from_versions
        return [UpgradeSource(version=self.from_version, image=self.from_image)]

    def external_db_source_versions(
        self, database: Optional[str] = None
    ) -> List[UpgradeSource]:
        """Starting versions for external database upgrade tests.

        A database-specific entry takes precedence over the shared external
        database from_versions, which in turn falls back to the embedded
        upgrade starting versions.
        """
        if database:
            sources = self.external_db.databases.get(database)
            if sources:
                return sources
        if self.external_db.from_versions:
            return self.external_db.from_versions
        return self.source_versions()

    def external_db_to_version(self) -> str:
        """Target version for external database upgrade tests."""
        return self.external_db.to_version or self.to_version

    def external_db_to_image(self) -> str:
        """Target image for external database upgrade tests."""
        return self.external_db.to_image or self.to_image


@dataclass
class TestBehaviorConfig:
    """Test behavior configuration."""

    cleanup: bool = True
    retry_count: int = 2
    retry_interval: int = 10
    artifacts_dir: str = "./e2e-artifacts"
    save_logs_on_failure: bool = True


@dataclass
class MonitoringConfig:
    """Monitoring configuration."""

    grafana_url: str = ""
    prometheus_url: str = ""


@dataclass
class AirgapVersionConfig:
    """A gpustack/CUDA/vLLM version triple for the airgap sandbox."""

    gpustack_tag: str = ""
    cuda_version: str = ""
    vllm_version: str = ""


@dataclass
class AirgapConfig:
    """Airgap offline-deployment sandbox configuration.

    The sandbox (e2e/fixtures/airgap/sandbox/) reproduces the offline
    topology on a single GPU host: a Docker-in-Docker workspace on an
    internal-only network pulls GPUStack and runner images through a
    private registry mirror, then serves the UI on a published port.
    """

    enabled: bool = False
    # SSH target of the GPU host, e.g. seal@192.168.50.13
    host: str = ""
    port: int = 22
    # Sandbox scripts location on the host
    sandbox_dir: str = "~/airgap-sandbox"
    # Sandbox data root on the host; must be a real filesystem (ext4/xfs)
    # with ~100GB free — NOT a network or otherwise unreliable volume
    data_dir: str = "~/airgap-data"
    # Version under test; also the base for the version-switch test
    version: AirgapVersionConfig = field(default_factory=AirgapVersionConfig)
    # Optional newer triple for the upgrade test (TC5): the sandbox
    # restarts gpustack over the existing data directory, exercising the
    # offline upgrade path (schema migration included). Empty disables TC5.
    upgrade_to: AirgapVersionConfig = field(default_factory=AirgapVersionConfig)
    model_repo: str = "Qwen/Qwen3.5-0.8B"
    model_name: str = "qwen35-airgap"
    container_name: str = "gpustack-test"
    bootstrap_password: str = "123456"
    # Low utilization by default: the sandbox shares the host GPU with
    # whatever else runs on the QA box
    gpu_mem_util: float = 0.25
    registry_port: int = 5000
    ui_port: int = 8080
    # Override for reaching the sandbox UI from the test runner when the
    # SSH host name is not the routable address (default http://<host>:<ui_port>)
    server_url: str = ""
    # True: every session runs the full clean round (reset + prep + start),
    # exercising the offline fresh-install path. False (default): a healthy
    # sandbox from a previous round that already runs the configured
    # version is reused, so iterating on single cases stays fast.
    fresh_round: bool = False


_DURATION_UNITS = {"s": 1, "m": 60, "h": 3600}


def parse_duration(text: str) -> int:
    """Parse a duration such as "90s", "20m", "10h" or "1h30m" into seconds.

    Args:
        text: One or more "<number><s|m|h>" parts, which are summed.

    Returns:
        Duration in seconds.

    Raises:
        ValueError: The text is not a sum of supported duration parts.
    """
    normalized = str(text).strip().lower()
    if not re.fullmatch(r"\d+\s*[smh](\s*\d+\s*[smh])*", normalized):
        raise ValueError(
            f"Invalid duration: {text!r} (expected e.g. 90s, 20m, 10h or 1h30m)"
        )
    return sum(
        int(count) * _DURATION_UNITS[unit]
        for count, unit in re.findall(r"(\d+)\s*([smh])", normalized)
    )


@dataclass
class SoakCoverageConfig:
    """What the load of an engine soak has to reach to count as a test.

    The targets name the engine states the run exists to exercise. A run
    with no finding that did not reach one of them is judged INCONCLUSIVE
    rather than PASS: nothing went wrong, but the path that goes wrong was
    never entered. Zero turns a target off.
    """

    # Peak KV cache usage every replica must reach, in percent
    kv_usage_peak: float = 85.0
    # Requests every replica must have had preempted over the steady state
    preemptions: int = 1
    # Peak requests in flight at the replicas (running or waiting), as a
    # fraction of ``SoakConfig.concurrency``
    inflight_ratio: float = 0.8


@dataclass
class SoakDeploymentConfig:
    """Model deployment inputs for an engine soak."""

    mode: str = "managed"
    repo_id: str = ""
    source: str = ""
    name: str = ""
    backend_parameters: List[str] = field(default_factory=list)
    env: Dict[str, str] = field(default_factory=dict)
    gpu_selector: Dict = field(default_factory=dict)
    worker_selector: Dict[str, str] = field(default_factory=dict)
    deploy_timeout: int = 0
    detector_recovery_timeout: int = 420


@dataclass
class SoakConfig:
    """Engine soak scenario configuration.

    The scenario deploys or attaches to a model and keeps a mixed load
    running against its replicas, sampling every replica and the host for
    the whole run.
    """

    # Load time (see parse_duration). The first ``warmup`` of it is excluded
    # from the steady-state criteria.
    duration: str = "10h"
    warmup: str = "30m"
    # Replicas of the deployed model, and the vLLM --gpu-memory-utilization
    # each one is started with. Without vGPU, replicas pack onto a GPU until
    # their utilization claims no longer fit. The utilization sizes each
    # replica's KV cache, not its context length: GPUStack caps the context
    # at 8192 tokens unless the model sets --max-model-len itself.
    replicas: int = 9
    gpu_memory_utilization: float = 0.15
    # Requests kept in flight through the gateway
    concurrency: int = 32
    # Seconds between observer samples of the replicas; the host is sampled
    # every other round
    sample_interval: int = 30
    # Fraction of requests sent as SSE streams, and of those aborted by the
    # client after the first chunk
    stream_ratio: float = 0.8
    abort_ratio: float = 0.01
    # Fraction of requests made invalid on purpose; they must answer 4xx
    invalid_ratio: float = 0.002
    # Seconds between canary rounds of fixed prompts with fixed answers
    canary_interval: int = 300
    # Directory the run report is written to; each run gets its own
    # subdirectory inside it
    report_dir: str = "test-reports"
    # Engine states the load has to reach for a clean run to count as tested
    coverage: SoakCoverageConfig = field(default_factory=SoakCoverageConfig)
    deployment: SoakDeploymentConfig = field(default_factory=SoakDeploymentConfig)


@dataclass
class TargetConfig:
    """Complete engine and accelerator coordinate for a release run."""

    engine: str = ""
    engine_version: str = ""
    accelerator: str = ""
    accelerator_version: str = ""
    accelerator_variant: str = ""
    platform: str = ""
    gpu_model: str = ""
    compute_capability: str = ""
    selection_mode: str = "auto"
    runner_image: str = ""
    expected_runtime_versions: Dict[str, str] = field(default_factory=dict)
    host_driver_version: str = ""
    host_runtime_version: str = ""


@dataclass
class E2EConfig:
    """E2E test complete configuration."""

    # Test mode:
    # - connect: use an existing GPUStack deployment (server section)
    # - deploy: deploy a session-shared GPUStack container via Docker
    # - auto: connect when server.url is reachable, otherwise deploy
    test_mode: str = "auto"
    # Product edition under test: community or enterprise. Selects the
    # default deployment image when docker.image is not set.
    edition: str = COMMUNITY_EDITION
    # Enterprise license file imported automatically after deployment when
    # the server under test is enterprise edition 2.3.1 or later
    license_file: str = ""
    release_validation: bool = False
    run_id: str = ""
    # Run provenance recorded in the release manifest. Local runs may leave
    # them empty; CI acceptance requires them.
    run_url: str = ""
    triggered_by: str = ""
    # Candidate runner catalog for a release run: the JSON file to inject
    # as the server's custom built-in-backend source, and its canonical
    # SHA256 (see e2e/utils/catalog_plan.py). Empty keeps the packaged
    # catalog.
    runner_catalog_file: str = ""
    runner_catalog_sha256: str = ""
    target: TargetConfig = field(default_factory=TargetConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    ssh: SSHConfig = field(default_factory=SSHConfig)
    docker: DockerConfig = field(default_factory=DockerConfig)
    postgres: PostgresConfig = field(default_factory=PostgresConfig)
    mysql: MySQLConfig = field(default_factory=MySQLConfig)
    opengauss: OpenGaussConfig = field(default_factory=OpenGaussConfig)
    oceanbase: OceanBaseConfig = field(default_factory=OceanBaseConfig)
    gpu: GPUConfig = field(default_factory=GPUConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)
    worker: WorkerConfig = field(default_factory=WorkerConfig)
    providers: ProvidersConfig = field(default_factory=ProvidersConfig)
    upgrade: UpgradeConfig = field(default_factory=UpgradeConfig)
    test: TestBehaviorConfig = field(default_factory=TestBehaviorConfig)
    monitoring: MonitoringConfig = field(default_factory=MonitoringConfig)
    airgap: AirgapConfig = field(default_factory=AirgapConfig)
    soak: SoakConfig = field(default_factory=SoakConfig)

    def docker_image(self) -> str:
        """Deployment image: an explicit docker.image wins, otherwise the
        edition's repository tagged with docker.version."""
        return self.docker.image or default_image_for_edition(
            self.edition, self.docker.version
        )


def _dict_to_dataclass(cls, data: dict):
    """Recursively convert dict to dataclass."""
    if data is None:
        return cls()

    field_types = {f.name: f.type for f in cls.__dataclass_fields__.values()}
    kwargs = {}

    for key, value in data.items():
        if key not in field_types:
            continue

        field_type = field_types[key]

        # Handle lists of dataclasses
        if get_origin(field_type) is list:
            item_type = get_args(field_type)[0]
            if hasattr(item_type, "__dataclass_fields__"):
                kwargs[key] = [
                    _dict_to_dataclass(item_type, item) for item in (value or [])
                ]
            else:
                kwargs[key] = value
        # Handle dicts of dataclass lists (e.g. per-database upgrade sources)
        elif get_origin(field_type) is dict:
            args = get_args(field_type)
            if (
                len(args) == 2
                and get_origin(args[1]) is list
                and hasattr(get_args(args[1])[0], "__dataclass_fields__")
            ):
                item_type = get_args(args[1])[0]
                kwargs[key] = {
                    name: [
                        _dict_to_dataclass(item_type, item) for item in (items or [])
                    ]
                    for name, items in (value or {}).items()
                }
            else:
                kwargs[key] = value
        # Handle nested dataclasses
        elif hasattr(field_type, "__dataclass_fields__"):
            kwargs[key] = _dict_to_dataclass(field_type, value or {})
        else:
            kwargs[key] = value

    return cls(**kwargs)


def load_config(config_path: Optional[str] = None) -> E2EConfig:
    """
    Load E2E test configuration.

    Priority:
    1. Environment variables (highest)
    2. Config file
    3. Default values (lowest)

    Environment variables:
    - E2E_TEST_MODE: Test mode (connect, deploy, auto)
    - E2E_EDITION: Product edition (community, enterprise)
    - E2E_LICENSE_FILE: Enterprise license file imported after deployment
      (enterprise edition 2.3.1 or later)
    - GPUSTACK_SERVER_URL: Server URL
    - GPUSTACK_ADMIN_PASSWORD: Admin password
    - GPUSTACK_API_KEY: API key
    - E2E_DOCKER_IMAGE: Docker image for deployment tests
    - E2E_DOCKER_VERSION: Image tag combined with the edition's repository
      when E2E_DOCKER_IMAGE is not set
    - E2E_GPU_TYPE: GPU type (nvidia, amd, ascend, cpu; comma-separated
      for clusters with heterogeneous GPUs)
    - E2E_MODEL_SOURCE: Model source for repository-based deployments
      (huggingface, model_scope)
    - E2E_SSH_HOST: SSH target ([user@]host) for remote command execution
    - E2E_SSH_PORT: SSH port
    - E2E_SKIP_CLEANUP: Skip cleanup after tests
    - E2E_AIRGAP_ENABLED / E2E_AIRGAP_HOST: enable the airgap offline
      suite and point it at the GPU host (full version config via the
      config file's airgap section)
    - E2E_SOAK_DURATION / E2E_SOAK_REPLICAS / E2E_SOAK_CONCURRENCY /
      E2E_SOAK_GPU_MEM_UTIL: engine soak load time, replica count,
      in-flight requests and per-replica vLLM memory utilization (full
      settings via the config file's soak section)
    - E2E_SOAK_COVERAGE_KV_PEAK / E2E_SOAK_COVERAGE_PREEMPTIONS /
      E2E_SOAK_COVERAGE_INFLIGHT_RATIO: engine states the soak load has to
      reach for a clean run to count as tested (soak.coverage section)
    - E2E_CONFIG_FILE: Config file path
    """
    # Determine config file path
    if config_path is None:
        config_path = os.environ.get("E2E_CONFIG_FILE")

    if config_path is None:
        # Default config file paths
        default_paths = [
            Path(__file__).parent.parent / "config.yaml",
            Path.cwd() / "e2e" / "config.yaml",
            Path.cwd() / "config.yaml",
        ]
        for path in default_paths:
            if path.exists():
                config_path = str(path)
                break

    # Load config file
    config_data = {}
    if config_path and Path(config_path).exists():
        with open(config_path, "r", encoding="utf-8") as f:
            config_data = yaml.safe_load(f) or {}

    # Build config object
    config = _dict_to_dataclass(E2EConfig, config_data)

    if config.test_mode not in ("connect", "deploy", "auto"):
        raise ValueError(
            f"Invalid test_mode: {config.test_mode} "
            "(expected connect, deploy or auto)"
        )

    _apply_env_overrides(config)

    if config.edition not in EDITIONS:
        raise ValueError(
            f"Invalid edition: {config.edition} (expected {' or '.join(EDITIONS)})"
        )
    if config.models.source not in MODEL_SOURCES:
        raise ValueError(
            f"Invalid model source: {config.models.source} "
            f"(expected {' or '.join(MODEL_SOURCES)})"
        )
    deployment = config.soak.deployment
    if deployment.mode not in ("managed", "existing"):
        raise ValueError(
            f"Invalid soak deployment mode: {deployment.mode} "
            "(expected managed or existing)"
        )
    if deployment.source and deployment.source not in MODEL_SOURCES:
        raise ValueError(
            f"Invalid soak deployment source: {deployment.source} "
            f"(expected {' or '.join(MODEL_SOURCES)})"
        )
    if deployment.mode == "existing" and not deployment.name.strip():
        raise ValueError("soak.deployment.name is required in existing mode")
    return config


def _apply_env_overrides(config: E2EConfig) -> None:
    """Apply environment variable overrides (highest priority)."""
    if os.environ.get("E2E_TEST_MODE"):
        config.test_mode = os.environ["E2E_TEST_MODE"]
    if config.test_mode not in ("connect", "deploy", "auto"):
        raise ValueError(
            f"Invalid test_mode: {config.test_mode} "
            "(expected connect, deploy or auto)"
        )
    if os.environ.get("E2E_EDITION"):
        config.edition = os.environ["E2E_EDITION"]
    if os.environ.get("E2E_LICENSE_FILE"):
        config.license_file = os.environ["E2E_LICENSE_FILE"]
    if os.environ.get("E2E_GPU_TYPE"):
        config.gpu.type = os.environ["E2E_GPU_TYPE"]
    if os.environ.get("E2E_MODEL_SOURCE"):
        config.models.source = os.environ["E2E_MODEL_SOURCE"]
    if os.environ.get("E2E_SKIP_CLEANUP", "").lower() in ("true", "1", "yes"):
        config.test.cleanup = False
    _apply_connection_env_overrides(config)
    _apply_docker_env_overrides(config)
    _apply_target_env_overrides(config)
    _apply_airgap_env_overrides(config)
    _apply_soak_env_overrides(config)


def _apply_connection_env_overrides(config: E2EConfig) -> None:
    """Apply server credential and SSH environment overrides."""
    if os.environ.get("GPUSTACK_SERVER_URL"):
        config.server.url = os.environ["GPUSTACK_SERVER_URL"]
    if os.environ.get("GPUSTACK_ADMIN_PASSWORD"):
        config.server.admin_password = os.environ["GPUSTACK_ADMIN_PASSWORD"]
        config.docker.bootstrap_password = os.environ["GPUSTACK_ADMIN_PASSWORD"]
    if os.environ.get("GPUSTACK_API_KEY"):
        config.server.api_key = os.environ["GPUSTACK_API_KEY"]
    if os.environ.get("E2E_SSH_HOST"):
        config.ssh.host = os.environ["E2E_SSH_HOST"]
    if os.environ.get("E2E_SSH_PORT"):
        config.ssh.port = int(os.environ["E2E_SSH_PORT"])


def _apply_docker_env_overrides(config: E2EConfig) -> None:
    """Apply docker deployment environment overrides."""
    if os.environ.get("E2E_DOCKER_IMAGE"):
        config.docker.image = os.environ["E2E_DOCKER_IMAGE"]
    if os.environ.get("E2E_DOCKER_VERSION"):
        config.docker.version = os.environ["E2E_DOCKER_VERSION"]
    if os.environ.get("E2E_DOCKER_PORT"):
        config.docker.port = int(os.environ["E2E_DOCKER_PORT"])
    if os.environ.get("E2E_DOCKER_HEALTH_TIMEOUT"):
        config.docker.health_timeout = int(os.environ["E2E_DOCKER_HEALTH_TIMEOUT"])


def _apply_target_env_overrides(config: E2EConfig) -> None:
    """Apply release mode, target and host environment overrides."""
    if os.environ.get("E2E_RELEASE_VALIDATION"):
        config.release_validation = os.environ["E2E_RELEASE_VALIDATION"].lower() in (
            "true",
            "1",
            "yes",
        )
    github_run_id = os.environ.get("GITHUB_RUN_ID", "")
    github_attempt = os.environ.get("GITHUB_RUN_ATTEMPT", "")
    run_id = os.environ.get("E2E_RUN_ID") or "-".join(
        part for part in (github_run_id, github_attempt) if part
    )
    if run_id:
        config.run_id = run_id
    target_env = {
        "E2E_TARGET_ENGINE": "engine",
        "E2E_TARGET_ENGINE_VERSION": "engine_version",
        "E2E_TARGET_ACCELERATOR": "accelerator",
        "E2E_TARGET_ACCELERATOR_VERSION": "accelerator_version",
        "E2E_TARGET_ACCELERATOR_VARIANT": "accelerator_variant",
        "E2E_TARGET_PLATFORM": "platform",
        "E2E_TARGET_GPU_MODEL": "gpu_model",
        "E2E_TARGET_COMPUTE_CAPABILITY": "compute_capability",
        "E2E_TARGET_SELECTION_MODE": "selection_mode",
        "E2E_TARGET_RUNNER_IMAGE": "runner_image",
        "E2E_HOST_DRIVER_VERSION": "host_driver_version",
        "E2E_HOST_RUNTIME_VERSION": "host_runtime_version",
    }
    for variable, attribute in target_env.items():
        if os.environ.get(variable):
            setattr(config.target, attribute, os.environ[variable])
    # Provenance priority: E2E_* variable, then the GitHub defaults, then
    # whatever the config file provided.
    config.run_url = (
        os.environ.get("E2E_RUN_URL") or _github_run_url() or config.run_url
    )
    config.triggered_by = (
        os.environ.get("E2E_TRIGGERED_BY")
        or os.environ.get("GITHUB_EVENT_NAME", "")
        or config.triggered_by
    )
    if os.environ.get("E2E_RUNNER_CATALOG_FILE"):
        config.runner_catalog_file = os.environ["E2E_RUNNER_CATALOG_FILE"]
    if os.environ.get("E2E_RUNNER_CATALOG_SHA256"):
        config.runner_catalog_sha256 = os.environ["E2E_RUNNER_CATALOG_SHA256"]


def _github_run_url() -> str:
    """Workflow run URL from the variables GitHub defines.

    GitHub Actions has no GITHUB_RUN_URL variable, so accept one when a
    runner provides it explicitly and otherwise assemble the documented
    form from server, repository and run id.
    """
    if os.environ.get("GITHUB_RUN_URL"):
        return os.environ["GITHUB_RUN_URL"]
    server = os.environ.get("GITHUB_SERVER_URL", "")
    repository = os.environ.get("GITHUB_REPOSITORY", "")
    run_id = os.environ.get("GITHUB_RUN_ID", "")
    if server and repository and run_id:
        return f"{server}/{repository}/actions/runs/{run_id}"
    return ""


def _apply_soak_env_overrides(config: E2EConfig) -> None:
    """Apply the engine soak scenario environment overrides."""
    if os.environ.get("E2E_SOAK_DURATION"):
        config.soak.duration = os.environ["E2E_SOAK_DURATION"]
    if os.environ.get("E2E_SOAK_REPLICAS"):
        config.soak.replicas = int(os.environ["E2E_SOAK_REPLICAS"])
    if os.environ.get("E2E_SOAK_CONCURRENCY"):
        config.soak.concurrency = int(os.environ["E2E_SOAK_CONCURRENCY"])
    if os.environ.get("E2E_SOAK_GPU_MEM_UTIL"):
        config.soak.gpu_memory_utilization = float(os.environ["E2E_SOAK_GPU_MEM_UTIL"])
    coverage = config.soak.coverage
    if os.environ.get("E2E_SOAK_COVERAGE_KV_PEAK"):
        coverage.kv_usage_peak = float(os.environ["E2E_SOAK_COVERAGE_KV_PEAK"])
    if os.environ.get("E2E_SOAK_COVERAGE_PREEMPTIONS"):
        coverage.preemptions = int(os.environ["E2E_SOAK_COVERAGE_PREEMPTIONS"])
    if os.environ.get("E2E_SOAK_COVERAGE_INFLIGHT_RATIO"):
        coverage.inflight_ratio = float(os.environ["E2E_SOAK_COVERAGE_INFLIGHT_RATIO"])


def _apply_airgap_env_overrides(config: E2EConfig) -> None:
    """Apply the airgap-suite environment overrides."""
    if os.environ.get("E2E_AIRGAP_ENABLED", "").lower() in ("true", "1", "yes"):
        config.airgap.enabled = True
    if os.environ.get("E2E_AIRGAP_HOST"):
        config.airgap.host = os.environ["E2E_AIRGAP_HOST"]
        config.airgap.enabled = True
    if os.environ.get("E2E_AIRGAP_FRESH_ROUND", "").lower() in ("true", "1", "yes"):
        config.airgap.fresh_round = True
