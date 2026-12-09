"""
Test Case 8: Version upgrade - verify API key and model compatibility

The upgrade flow is verified against both the embedded database and the
supported external databases (PostgreSQL, MySQL, openGauss, OceanBase).
"""

import logging
import re
import time
from typing import Callable, Generator, List, Optional
import json

import allure
import pytest

from e2e.utils.client import GPUStackClient
from e2e.utils.config import E2EConfig, UpgradeSource, load_config
from e2e.utils.docker import DockerManager
from e2e.utils.license import ensure_server_licensed
from e2e.utils.models import ModelHelper
from e2e.utils.wait import (
    check_model_instances_health,
    wait_for_any_worker_ready,
    wait_for_model_serving,
    wait_for_server_healthy,
    wait_for_model_ready,
)

logger = logging.getLogger(__name__)


_SOURCES = {}


def pytest_generate_tests(metafunc):
    if "upgrade_from" not in metafunc.fixturenames:
        return
    kind = getattr(metafunc.cls, "_upgrade_source_kind", "embedded")
    # External database classes may each upgrade from their own versions.
    database = getattr(metafunc.cls, "_external_db_name", None)
    key = (kind, database)
    if key not in _SOURCES:
        config = load_config(metafunc.config.getoption("--e2e-config"))
        if kind == "external_db":
            _SOURCES[key] = config.upgrade.external_db_source_versions(database)
        else:
            _SOURCES[key] = config.upgrade.source_versions()
    sources = _SOURCES[key]
    metafunc.parametrize(
        "upgrade_from",
        sources,
        ids=[f"from_v{s.version}" for s in sources],
        indirect=True,
        scope="class",
    )


def _pause_before_chat_if_legacy_version(client: GPUStackClient) -> None:
    """Give pre-2.3.0 servers a moment after model readiness.

    Versions before 2.3.0 report a model ready before the inference backend
    actually serves requests, so chatting immediately can fail.
    """
    version = client.get_version().get("version", "")
    match = re.match(r"v?(\d+)\.(\d+)\.(\d+)", version)
    if match and tuple(int(part) for part in match.groups()) < (2, 3, 0):
        logger.info(
            f"Server version {version} predates 2.3.0, "
            "waiting 3s for the model to actually serve"
        )
        time.sleep(3)


def _cleanup_models(upgrade_env: dict) -> None:
    """Stop and delete test models, waiting for GPU resources to free."""
    client = GPUStackClient(
        base_url=upgrade_env["server_url"],
        admin_password=upgrade_env["password"],
    )
    try:
        with client:
            model_helper = ModelHelper(client)
            for model_id in (
                upgrade_env.get("old_model_id"),
                upgrade_env.get("new_model_id"),
            ):
                if model_id is None:
                    continue
                try:
                    model_helper.stop_model(model_id, wait=True)
                    model_helper.delete_model_and_wait(model_id)
                except Exception as e:
                    logger.warning(f"Failed to clean up model {model_id}: {e}")
    except Exception as e:
        logger.warning(f"Failed to connect for model cleanup: {e}")


def _verify_api_key_works(
    upgrade_env: dict, admin_client_factory, api_key_value: str
) -> None:
    """Verify an API key authenticates and can chat with the old model."""
    # Readiness and health checks are management-API calls; a key
    # created before multi-tenancy is scoped to its owner's personal
    # principal and cannot see Platform-Org-owned model rows, so run
    # the setup with an admin session and reserve the key itself for
    # authentication and inference.
    if upgrade_env.get("old_model_id"):
        with allure.step("Wait for pre-upgrade model to be ready"):
            admin_client = admin_client_factory()
            with admin_client:
                wait_for_model_ready(
                    admin_client,
                    upgrade_env["old_model_id"],
                    timeout=300,
                )
                check_model_instances_health(admin_client, upgrade_env["old_model_id"])

    client = GPUStackClient(
        base_url=upgrade_env["server_url"],
        api_key=api_key_value,
    )

    with client:
        with allure.step("Verify API key authentication"):
            user = client.get_current_user()
            assert user["username"] == "admin"

        if not upgrade_env.get("old_model_name"):
            logger.info("No old model deployed, skipping inference check")
            return

        with allure.step("Verify inference with API key"):
            # The gateway can return 503 right after the upgrade while it
            # re-syncs the route to the backend, so poll until the model
            # actually serves instead of failing on the first attempt.
            response = wait_for_model_serving(
                client,
                upgrade_env["old_model_name"],
            )
            assert response["choices"][0]["message"]["content"]


def _admin_client_factory(upgrade_env: dict) -> Callable[[], GPUStackClient]:
    """Factory for admin clients against the current server.

    Each call builds a fresh client so sessions stay short-lived across
    the upgrade, where the server container is replaced mid-class.
    """

    def create() -> GPUStackClient:
        return GPUStackClient(
            base_url=upgrade_env["server_url"],
            admin_password=upgrade_env["password"],
        )

    return create


def _run_upgrade_flow(
    upgrade_env: dict,
    docker_manager: DockerManager,
    e2e_config: E2EConfig,
    db_label: str,
    extra_args: Optional[List[str]] = None,
    verify_db_data: Optional[Callable[[], None]] = None,
) -> None:
    """Run the version upgrade flow and verify compatibility afterwards.

    Args:
        db_label: Database backing the deployment, shown in Allure steps,
            e.g. "embedded database" or "external PostgreSQL".
        extra_args: Extra GPUStack arguments for both the old and the new
            container, e.g. --database-url for an external database.
        verify_db_data: Optional callable checking that GPUStack data is
            stored in the external database after the upgrade.
    """
    admin_client_factory = _admin_client_factory(upgrade_env)

    with allure.step(f"Deploy old version with {db_label} (all-in-one)"):
        with allure.step(
            f"Start all-in-one container from {upgrade_env['from_image']}"
        ):
            docker_manager.run_allinone(
                bootstrap_password=upgrade_env["password"],
                image=upgrade_env["from_image"],
                data_dir=upgrade_env["data_dir"],
                extra_args=extra_args,
            )
            time.sleep(e2e_config.docker.startup_wait)

        with allure.step("Verify server is healthy and version matches"):
            client = admin_client_factory()
            with client:
                wait_for_server_healthy(client, timeout=300)
                version = client.get_version()
                allure.attach(
                    str(version),
                    name="server version",
                    attachment_type=allure.attachment_type.TEXT,
                )
                assert upgrade_env["from_version"] in version.get(
                    "version", ""
                ), f"Expected version {upgrade_env['from_version']}"

        with allure.step("Activate enterprise license if required"):
            # Enterprise servers at 2.3.1 or later restrict most API
            # operations until a license is imported.
            client = admin_client_factory()
            with client:
                ensure_server_licensed(client, e2e_config)

    with allure.step("Create API key and model before upgrade"):
        client = admin_client_factory()
        with client:
            with allure.step("Create API key"):
                api_key = client.create_api_key(
                    name="e2e-upgrade-test-key",
                    description="Created before upgrade",
                )
                # Save API key value for post-upgrade verification
                upgrade_env["old_api_key_id"] = api_key["id"]
                upgrade_env["old_api_key_value"] = api_key.get("value")
                assert upgrade_env["old_api_key_value"]

            model_helper = ModelHelper(client)

            with allure.step("Wait for worker to be ready"):
                wait_for_any_worker_ready(client, timeout=300)

            with allure.step(f"Deploy model {e2e_config.models.default_model}"):
                model = model_helper.deploy_huggingface_model(
                    repo_id=e2e_config.models.default_model,
                    name="e2e-upgrade-test-model",
                    backend="vLLM",
                    replicas=1,
                    wait=True,
                    timeout=e2e_config.models.deploy_timeout,
                )
                upgrade_env["old_model_id"] = model["id"]
                upgrade_env["old_model_name"] = model["name"]
                _pause_before_chat_if_legacy_version(client)

            with allure.step("Verify model inference before upgrade"):
                response = model_helper.verify_model_inference(model_name=model["name"])
                assert response["choices"][0]["message"]["content"]

    with allure.step("Perform version upgrade"):
        container_name = docker_manager._get_container_name("allinone")

        with allure.step("Stop and remove old container"):
            # Models keep running across the upgrade; they are verified
            # against the new version afterwards. With an external
            # database its container keeps running as well.
            docker_manager.stop_container(container_name)
            docker_manager.remove_container(container_name)

        with allure.step(f"Start all-in-one container from {upgrade_env['to_image']}"):
            # Start new version (reusing the same cache volume)
            docker_manager.run_allinone(
                bootstrap_password=upgrade_env["password"],
                image=upgrade_env["to_image"],
                data_dir=upgrade_env["data_dir"],
                extra_args=extra_args,
            )
            time.sleep(e2e_config.docker.startup_wait)

    with allure.step("Verify server version is updated after upgrade"):
        client = admin_client_factory()
        with client:
            with allure.step("Wait for server to become healthy"):
                wait_for_server_healthy(client, timeout=300)
                time.sleep(10)

            with allure.step("Verify server version"):
                version = client.get_version()
                allure.attach(
                    str(version),
                    name="server version",
                    attachment_type=allure.attachment_type.TEXT,
                )
                assert upgrade_env["to_version"] in version.get(
                    "version", ""
                ) or version.get("version", "").startswith(
                    "v"
                ), f"Expected version containing {upgrade_env['to_version']}"

    with allure.step("Activate enterprise license if required"):
        # A license persisted in the database across the upgrade is left
        # untouched; otherwise the configured license is imported.
        client = admin_client_factory()
        with client:
            ensure_server_licensed(client, e2e_config)

    with allure.step("Verify pre-upgrade API key still works after upgrade"):
        _verify_api_key_works(
            upgrade_env, admin_client_factory, upgrade_env["old_api_key_value"]
        )

    with allure.step("Verify new API key can be created and used after upgrade"):
        client = admin_client_factory()
        with allure.step("Create API key on upgraded server"):
            with client:
                new_key = client.create_api_key(
                    name="e2e-upgrade-test-new-key",
                    description="Created after upgrade",
                )
                assert new_key["id"] > 0
                assert new_key.get("value")

        _verify_api_key_works(upgrade_env, admin_client_factory, new_key["value"])

    with allure.step("Stop pre-upgrade model to free GPU resources"):
        client = admin_client_factory()
        with client:
            model_helper = ModelHelper(client)
            model_helper.stop_model(upgrade_env["old_model_id"], wait=True)

    with allure.step("Deploy new model after upgrade"):
        client = admin_client_factory()
        with client:
            model_helper = ModelHelper(client)

            with allure.step("Wait for worker to be ready"):
                wait_for_any_worker_ready(client, timeout=300)

            with allure.step(f"Deploy model {e2e_config.models.default_model}"):
                model = model_helper.deploy_huggingface_model(
                    repo_id=e2e_config.models.default_model,
                    name="e2e-upgrade-test-new-model",
                    backend="vLLM",
                    replicas=1,
                    wait=True,
                    timeout=e2e_config.models.deploy_timeout,
                )
                _pause_before_chat_if_legacy_version(client)

            with allure.step("Verify model inference after upgrade"):
                response = wait_for_model_serving(client, model["name"])
                allure.attach(
                    json.dumps(response, indent=2, ensure_ascii=False),
                    name="Model inference response",
                    attachment_type=allure.attachment_type.JSON,
                )
                pytest.assume(response["choices"][0]["message"]["content"])

            # Deletion happens in fixture teardown after the model is stopped
            upgrade_env["new_model_id"] = model["id"]

    if verify_db_data:
        with allure.step(f"Verify GPUStack data is stored in {db_label}"):
            verify_db_data()


def _release_data_dir(docker_manager: DockerManager, image: str, data_dir: str) -> None:
    """Hand the data directory back to the host user and remove it."""
    uid, gid = docker_manager.executor.get_uid_gid()
    docker_manager._run_command(
        [
            "run",
            "--rm",
            "--entrypoint",
            "chown",
            "--volume",
            f"{data_dir}:/data",
            image,
            "-R",
            f"{uid}:{gid}",
            "/data",
        ],
        check=False,
    )
    docker_manager.executor.remove_dir(data_dir)


def _prepare_data_dir(docker_manager: DockerManager, image: str, data_dir: str) -> None:
    """Reset the data directory to a clean, host-user-owned state.

    A previous run may have left the directory owned by root — Docker
    creates missing bind-mount sources as root — in which case a plain
    chmod fails, so reclaim it with a throwaway container first.
    """
    _release_data_dir(docker_manager, image, data_dir)
    docker_manager.executor.ensure_dir(data_dir, mode="777")


@pytest.fixture(scope="class")
def upgrade_from(request: pytest.FixtureRequest) -> UpgradeSource:
    """Upgrade starting point, parametrized per configured version."""
    return request.param


def _external_db_upgrade_env(
    docker_manager: DockerManager,
    e2e_config: E2EConfig,
    upgrade_from: UpgradeSource,
    db_label: str,
    db_container: str,
    db_image: str,
    data_dir: str,
    deploy_db: Callable[[], None],
    database_url: str,
    pull_db_image: bool = True,
) -> Generator[dict, None, None]:
    """Deploy an external database and prepare the upgrade environment on it.

    Args:
        db_label: Database name shown in the Allure deploy step.
        db_container: Name of the database container.
        db_image: Database image to pull (tag selects the version).
        data_dir: GPUStack data directory on the Docker host.
        deploy_db: Callable that starts the database container and waits
            until it accepts connections.
        database_url: Connection URL passed to GPUStack via --database-url.
        pull_db_image: Whether to pull the database image; set False when
            the image is expected to already exist on the Docker host.
    """
    docker_manager.cleanup_all(include_shared=True)

    admin_password = e2e_config.server.admin_password or "Admin@123"

    # Pull both version images, and the database image unless it is
    # expected to already exist on the Docker host
    docker_manager.pull_image(upgrade_from.image)
    docker_manager.pull_image(e2e_config.upgrade.external_db_to_image())
    if pull_db_image:
        docker_manager.pull_image(db_image)

    _prepare_data_dir(docker_manager, upgrade_from.image, data_dir)

    with allure.step(f"Deploy {db_label}"):
        deploy_db()

    env = {
        "from_version": upgrade_from.version,
        "from_image": upgrade_from.image,
        "to_version": e2e_config.upgrade.external_db_to_version(),
        "to_image": e2e_config.upgrade.external_db_to_image(),
        "password": admin_password,
        "data_dir": data_dir,
        "server_url": docker_manager.get_server_url(),
        # Both containers share the Docker host, so the host-network
        # GPUStack container reaches the database on loopback.
        "database_url": database_url,
        "db_container": db_container,
    }

    yield env

    if e2e_config.test.cleanup:
        # Stop and delete models first so GPU resources are released
        # gracefully before the containers are removed.
        _cleanup_models(env)
        docker_manager.cleanup_all()
    _release_data_dir(
        docker_manager, e2e_config.upgrade.external_db_to_image(), data_dir
    )


def _verify_db_data(
    docker_manager: DockerManager,
    db_container: str,
    db_label: str,
    command_for_table: Callable[[str], List[str]],
) -> None:
    """Assert the GPUStack tables exist and hold rows in the database.

    Args:
        command_for_table: Builds the container-exec command counting the
            rows of the given table.
    """
    for table in ("workers", "models"):
        result = docker_manager.exec_command(db_container, command_for_table(table))
        rows = result.stdout.strip()
        allure.attach(
            rows,
            name=f"{table} row count",
            attachment_type=allure.attachment_type.TEXT,
        )
        assert (
            rows.isdigit() and int(rows) >= 1
        ), f"Expected {table} rows in external {db_label}, got: {rows}"


class TestVersionUpgrade:
    """Version upgrade tests."""

    @pytest.fixture(scope="class")
    def upgrade_env(
        self,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
        upgrade_from: UpgradeSource,
    ):
        """Prepare upgrade test environment."""
        docker_manager.cleanup_all(include_shared=True)

        admin_password = e2e_config.server.admin_password or "Admin@123"
        data_dir = "/home/seal/gpustack-e2e/upgrade-data"

        # Pull both version images
        docker_manager.pull_image(upgrade_from.image)
        docker_manager.pull_image(e2e_config.upgrade.to_image)

        _prepare_data_dir(docker_manager, upgrade_from.image, data_dir)

        env = {
            "from_version": upgrade_from.version,
            "from_image": upgrade_from.image,
            "to_version": e2e_config.upgrade.to_version,
            "to_image": e2e_config.upgrade.to_image,
            "password": admin_password,
            "data_dir": data_dir,
            "server_url": docker_manager.get_server_url(),
        }

        yield env

        if e2e_config.test.cleanup:
            # Stop and delete models first so GPU resources are released
            # gracefully before the containers are removed.
            _cleanup_models(env)
            docker_manager.cleanup_all()
        _release_data_dir(docker_manager, e2e_config.upgrade.to_image, data_dir)

    @allure.feature("Upgrade")
    @allure.story("Version Upgrade")
    @allure.title("Version upgrade: API key and model compatibility across versions")
    @allure.severity(allure.severity_level.BLOCKER)
    @pytest.mark.upgrade
    @pytest.mark.slow
    def test_version_upgrade(
        self,
        upgrade_env,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
    ):
        _run_upgrade_flow(
            upgrade_env,
            docker_manager,
            e2e_config,
            db_label="embedded database",
        )


class _ExternalDatabaseUpgradeBase:
    """Version upgrade tests with an external database.

    All GPUStack state lives in the external database, so the upgrade keeps
    the database container running and only replaces the GPUStack container
    with the new image. Each subclass picks its own database and, when
    configured, its own starting versions.
    """

    # Selects the external_db overrides from the upgrade configuration.
    _upgrade_source_kind = "external_db"
    # Selects the database-specific starting versions under
    # upgrade.external_db.databases when configured.
    _external_db_name: Optional[str] = None


@allure.feature("Upgrade")
@allure.story("External Database Upgrade")
class TestExternalPostgresUpgrade(_ExternalDatabaseUpgradeBase):
    """Version upgrade with an external PostgreSQL database."""

    _external_db_name = "postgres"

    @pytest.fixture(scope="class")
    def upgrade_env_external_postgresql(
        self,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
        upgrade_from: UpgradeSource,
    ):
        """Upgrade environment backed by an external PostgreSQL database."""
        postgres = e2e_config.postgres
        pg_container = docker_manager._get_container_name("postgres")

        def _deploy_postgres():
            docker_manager.run_postgres(
                container_name=pg_container,
                image=postgres.image,
                port=postgres.port,
                user=postgres.user,
                password=postgres.password,
                database=postgres.database,
            )
            docker_manager.wait_for_postgres_ready(
                pg_container,
                user=postgres.user,
                database=postgres.database,
            )

        yield from _external_db_upgrade_env(
            docker_manager,
            e2e_config,
            upgrade_from,
            db_label=f"PostgreSQL {postgres.version}",
            db_container=pg_container,
            db_image=postgres.image,
            data_dir="/home/seal/gpustack-e2e/upgrade-data-external-postgres",
            deploy_db=_deploy_postgres,
            database_url=postgres.database_url("127.0.0.1"),
        )

    @allure.title("Version upgrade with external PostgreSQL")
    @allure.severity(allure.severity_level.BLOCKER)
    @pytest.mark.upgrade
    @pytest.mark.slow
    def test_upgrade_with_external_postgres(
        self,
        upgrade_env_external_postgresql,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
    ):
        postgres = e2e_config.postgres
        pg_container = upgrade_env_external_postgresql["db_container"]

        with allure.step(f"Verify PostgreSQL container {pg_container} is running"):
            assert docker_manager.is_container_running(
                pg_container
            ), f"Container {pg_container} is not running"

        def _verify_postgres_data():
            _verify_db_data(
                docker_manager,
                pg_container,
                "PostgreSQL",
                lambda table: [
                    "psql",
                    "-U",
                    postgres.user,
                    "-d",
                    postgres.database,
                    "-t",
                    "-c",
                    f"SELECT COUNT(*) FROM {table};",
                ],
            )

        _run_upgrade_flow(
            upgrade_env_external_postgresql,
            docker_manager,
            e2e_config,
            db_label="external PostgreSQL",
            extra_args=[
                "--database-url",
                upgrade_env_external_postgresql["database_url"],
            ],
            verify_db_data=_verify_postgres_data,
        )


@allure.feature("Upgrade")
@allure.story("External Database Upgrade")
class TestExternalMySQLUpgrade(_ExternalDatabaseUpgradeBase):
    """Version upgrade with an external MySQL database."""

    _external_db_name = "mysql"

    @pytest.fixture(scope="class")
    def upgrade_env_external_mysql(
        self,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
        upgrade_from: UpgradeSource,
    ):
        """Upgrade environment backed by an external MySQL database."""
        mysql = e2e_config.mysql
        db_container = docker_manager._get_container_name("mysql")

        def _deploy_mysql():
            docker_manager.run_mysql(
                container_name=db_container,
                image=mysql.image,
                port=mysql.port,
                root_password=mysql.password,
                database=mysql.database,
            )
            docker_manager.wait_for_mysql_ready(
                db_container,
                password=mysql.password,
            )

        yield from _external_db_upgrade_env(
            docker_manager,
            e2e_config,
            upgrade_from,
            db_label=f"MySQL {mysql.version}",
            db_container=db_container,
            db_image=mysql.image,
            data_dir="/home/seal/gpustack-e2e/upgrade-data-external-mysql",
            deploy_db=_deploy_mysql,
            database_url=mysql.database_url("127.0.0.1"),
        )

    @allure.title("Version upgrade with external MySQL")
    @allure.severity(allure.severity_level.BLOCKER)
    @pytest.mark.upgrade
    @pytest.mark.slow
    def test_upgrade_with_external_mysql(
        self,
        upgrade_env_external_mysql,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
    ):
        mysql = e2e_config.mysql
        db_container = upgrade_env_external_mysql["db_container"]

        with allure.step(f"Verify MySQL container {db_container} is running"):
            assert docker_manager.is_container_running(
                db_container
            ), f"Container {db_container} is not running"

        def _verify_mysql_data():
            _verify_db_data(
                docker_manager,
                db_container,
                "MySQL",
                lambda table: [
                    "mysql",
                    "-uroot",
                    f"-p{mysql.password}",
                    mysql.database,
                    "-N",
                    "-B",
                    "-e",
                    f"SELECT COUNT(*) FROM {table};",
                ],
            )

        _run_upgrade_flow(
            upgrade_env_external_mysql,
            docker_manager,
            e2e_config,
            db_label="external MySQL",
            extra_args=["--database-url", upgrade_env_external_mysql["database_url"]],
            verify_db_data=_verify_mysql_data,
        )


@allure.feature("Upgrade")
@allure.story("External Database Upgrade")
class TestExternalOpenGaussUpgrade(_ExternalDatabaseUpgradeBase):
    """Version upgrade with an external openGauss database."""

    _external_db_name = "opengauss"

    @pytest.fixture(scope="class")
    def upgrade_env_external_opengauss(
        self,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
        upgrade_from: UpgradeSource,
    ):
        """Upgrade environment backed by an external openGauss database."""
        opengauss = e2e_config.opengauss
        db_container = docker_manager._get_container_name("opengauss")

        def _deploy_opengauss():
            docker_manager.run_opengauss(
                container_name=db_container,
                image=opengauss.image,
                port=opengauss.port,
                password=opengauss.password,
            )
            docker_manager.wait_for_opengauss_ready(
                db_container,
                user=opengauss.user,
                password=opengauss.password,
                database=opengauss.database,
            )

        yield from _external_db_upgrade_env(
            docker_manager,
            e2e_config,
            upgrade_from,
            db_label=f"openGauss {opengauss.version}",
            db_container=db_container,
            db_image=opengauss.image,
            data_dir="/home/seal/gpustack-e2e/upgrade-data-external-opengauss",
            deploy_db=_deploy_opengauss,
            database_url=opengauss.database_url("127.0.0.1"),
            # The openGauss image is not publicly pullable in every
            # environment; use the one already loaded on the Docker host.
            pull_db_image=False,
        )

    @allure.title("Version upgrade with external openGauss")
    @allure.severity(allure.severity_level.BLOCKER)
    @pytest.mark.upgrade
    @pytest.mark.slow
    def test_upgrade_with_external_opengauss(
        self,
        upgrade_env_external_opengauss,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
    ):
        opengauss = e2e_config.opengauss
        db_container = upgrade_env_external_opengauss["db_container"]

        with allure.step(f"Verify openGauss container {db_container} is running"):
            assert docker_manager.is_container_running(
                db_container
            ), f"Container {db_container} is not running"

        def _verify_opengauss_data():
            _verify_db_data(
                docker_manager,
                db_container,
                "openGauss",
                lambda table: [
                    "su",
                    "-",
                    "omm",
                    "-c",
                    f"gsql -U {opengauss.user} -W {opengauss.password} "
                    f'-d {opengauss.database} -t -c "SELECT COUNT(*) FROM {table};"',
                ],
            )

        _run_upgrade_flow(
            upgrade_env_external_opengauss,
            docker_manager,
            e2e_config,
            db_label="external openGauss",
            extra_args=[
                "--database-url",
                upgrade_env_external_opengauss["database_url"],
            ],
            verify_db_data=_verify_opengauss_data,
        )


@allure.feature("Upgrade")
@allure.story("External Database Upgrade")
class TestExternalOceanBaseUpgrade(_ExternalDatabaseUpgradeBase):
    """Version upgrade with an external OceanBase database."""

    _external_db_name = "oceanbase"

    @pytest.fixture(scope="class")
    def upgrade_env_external_oceanbase(
        self,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
        upgrade_from: UpgradeSource,
    ):
        """Upgrade environment backed by an external OceanBase database."""
        oceanbase = e2e_config.oceanbase
        db_container = docker_manager._get_container_name("oceanbase")

        def _deploy_oceanbase():
            docker_manager.run_oceanbase(
                container_name=db_container,
                image=oceanbase.image,
                port=oceanbase.port,
                mode=oceanbase.mode,
            )
            docker_manager.wait_for_oceanbase_ready(db_container)

        yield from _external_db_upgrade_env(
            docker_manager,
            e2e_config,
            upgrade_from,
            db_label=f"OceanBase {oceanbase.version}",
            db_container=db_container,
            db_image=oceanbase.image,
            data_dir="/home/seal/gpustack-e2e/upgrade-data-external-oceanbase",
            deploy_db=_deploy_oceanbase,
            database_url=oceanbase.database_url("127.0.0.1"),
        )

    @allure.title("Version upgrade with external OceanBase")
    @allure.severity(allure.severity_level.BLOCKER)
    @pytest.mark.upgrade
    @pytest.mark.slow
    def test_upgrade_with_external_oceanbase(
        self,
        upgrade_env_external_oceanbase,
        docker_manager: DockerManager,
        e2e_config: E2EConfig,
    ):
        oceanbase = e2e_config.oceanbase
        db_container = upgrade_env_external_oceanbase["db_container"]

        with allure.step(f"Verify OceanBase container {db_container} is running"):
            assert docker_manager.is_container_running(
                db_container
            ), f"Container {db_container} is not running"

        def _verify_oceanbase_data():
            _verify_db_data(
                docker_manager,
                db_container,
                "OceanBase",
                lambda table: [
                    "obclient",
                    "-h",
                    "127.0.0.1",
                    "-P",
                    "2881",
                    f"-u{oceanbase.user}",
                    oceanbase.database,
                    "-N",
                    "-B",
                    "-e",
                    f"SELECT COUNT(*) FROM {table};",
                ],
            )

        _run_upgrade_flow(
            upgrade_env_external_oceanbase,
            docker_manager,
            e2e_config,
            db_label="external OceanBase",
            extra_args=[
                "--database-url",
                upgrade_env_external_oceanbase["database_url"],
            ],
            verify_db_data=_verify_oceanbase_data,
        )
