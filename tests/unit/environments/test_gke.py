"""Unit tests for GKE environment's KubernetesClientManager.

Tests the thread-safety fix where each caller of get_client() receives
its own CoreV1Api backed by a dedicated ApiClient, preventing the
kubernetes stream() monkey-patching race condition.
"""

from unittest.mock import MagicMock

import pytest

from harbor.environments.gke import KubernetesClientManager


@pytest.fixture(autouse=True)
def _reset_singleton():
    """Reset the KubernetesClientManager singleton between tests."""
    KubernetesClientManager._instance = None
    yield
    KubernetesClientManager._instance = None


@pytest.fixture
def mock_k8s(monkeypatch):
    """Mock kubernetes client and config modules."""
    mock_api_client_cls = MagicMock()
    mock_core_v1_cls = MagicMock()

    # Each call to CoreV1Api() should return a distinct mock
    mock_core_v1_cls.side_effect = lambda *args, **kwargs: MagicMock(
        name=f"CoreV1Api-{mock_core_v1_cls.call_count}"
    )
    # Each call to ApiClient() should return a distinct mock
    mock_api_client_cls.side_effect = lambda *args, **kwargs: MagicMock(
        name=f"ApiClient-{mock_api_client_cls.call_count}"
    )

    monkeypatch.setattr(
        "harbor.environments.gke.k8s_client.CoreV1Api", mock_core_v1_cls
    )
    monkeypatch.setattr(
        "harbor.environments.gke.k8s_client.ApiClient", mock_api_client_cls
    )
    monkeypatch.setattr(
        "harbor.environments.gke.k8s_config.load_kube_config", MagicMock()
    )

    return {
        "CoreV1Api": mock_core_v1_cls,
        "ApiClient": mock_api_client_cls,
    }


class TestKubernetesClientManagerSingleton:
    @pytest.mark.asyncio
    async def test_get_instance_returns_same_instance(self):
        instance_a = await KubernetesClientManager.get_instance()
        instance_b = await KubernetesClientManager.get_instance()
        assert instance_a is instance_b

    @pytest.mark.asyncio
    async def test_reference_counting(self, mock_k8s):
        manager = await KubernetesClientManager.get_instance()

        await manager.get_client("cluster", "region", "project")
        assert manager._reference_count == 1

        await manager.get_client("cluster", "region", "project")
        assert manager._reference_count == 2

        await manager.release_client()
        assert manager._reference_count == 1

        await manager.release_client()
        assert manager._reference_count == 0

    @pytest.mark.asyncio
    async def test_release_does_not_go_negative(self, mock_k8s):
        manager = await KubernetesClientManager.get_instance()
        await manager.release_client()
        assert manager._reference_count == 0


class TestKubernetesClientManagerThreadSafety:
    """Tests for the per-caller ApiClient isolation fix.

    The kubernetes stream() function temporarily patches ApiClient.request
    with a WebSocket handler. If multiple environments share one ApiClient,
    a concurrent create_namespaced_pod() call can hit the WebSocket path
    instead of the REST path, causing 'Handshake status 200 OK' errors.
    """

    @pytest.mark.asyncio
    async def test_get_client_returns_distinct_instances(self, mock_k8s):
        """Each get_client() call must return a different CoreV1Api instance."""
        manager = await KubernetesClientManager.get_instance()

        client_a = await manager.get_client("cluster", "region", "project")
        client_b = await manager.get_client("cluster", "region", "project")

        assert client_a is not client_b

    @pytest.mark.asyncio
    async def test_get_client_creates_dedicated_api_client(self, mock_k8s):
        """Each CoreV1Api must be backed by its own ApiClient."""
        manager = await KubernetesClientManager.get_instance()

        await manager.get_client("cluster", "region", "project")
        await manager.get_client("cluster", "region", "project")

        # ApiClient() should have been called once per get_client() call,
        # plus once during _init_client for the initial CoreV1Api.
        # The key assertion: each get_client returns a CoreV1Api(ApiClient())
        assert mock_k8s["ApiClient"].call_count >= 2

    @pytest.mark.asyncio
    async def test_concurrent_clients_have_isolated_api_clients(self, mock_k8s):
        """Verify the ApiClient instances backing each CoreV1Api are distinct."""
        manager = await KubernetesClientManager.get_instance()

        client_a = await manager.get_client("cluster", "region", "project")
        client_b = await manager.get_client("cluster", "region", "project")

        # The CoreV1Api instances should be different objects
        assert client_a is not client_b

        # Verify CoreV1Api was called with an ApiClient argument for each
        # get_client() call (not counting the _init_client call)
        per_caller_calls = [
            call
            for call in mock_k8s["CoreV1Api"].call_args_list
            if call.args  # calls with positional args (the ApiClient)
        ]
        assert len(per_caller_calls) == 2

        # The ApiClient passed to each CoreV1Api should be different
        api_client_a = per_caller_calls[0].args[0]
        api_client_b = per_caller_calls[1].args[0]
        assert api_client_a is not api_client_b


class TestKubernetesClientManagerClusterValidation:
    @pytest.mark.asyncio
    async def test_rejects_different_cluster(self, mock_k8s):
        manager = await KubernetesClientManager.get_instance()
        await manager.get_client("cluster-a", "us-central1", "project-1")

        with pytest.raises(ValueError, match="Cannot connect to cluster"):
            await manager.get_client("cluster-b", "us-central1", "project-1")

    @pytest.mark.asyncio
    async def test_rejects_different_region(self, mock_k8s):
        manager = await KubernetesClientManager.get_instance()
        await manager.get_client("cluster", "us-central1", "project")

        with pytest.raises(ValueError, match="Cannot connect to cluster"):
            await manager.get_client("cluster", "us-east1", "project")

    @pytest.mark.asyncio
    async def test_rejects_different_project(self, mock_k8s):
        manager = await KubernetesClientManager.get_instance()
        await manager.get_client("cluster", "region", "project-a")

        with pytest.raises(ValueError, match="Cannot connect to cluster"):
            await manager.get_client("cluster", "region", "project-b")

    @pytest.mark.asyncio
    async def test_accepts_same_cluster(self, mock_k8s):
        manager = await KubernetesClientManager.get_instance()
        await manager.get_client("cluster", "region", "project")
        # Should not raise
        await manager.get_client("cluster", "region", "project")
