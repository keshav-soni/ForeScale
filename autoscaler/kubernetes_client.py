"""Small wrapper around the Kubernetes API used by the controller."""

from __future__ import annotations

from dataclasses import dataclass

from kubernetes import client, config


@dataclass
class DeploymentScaler:
    namespace: str
    deployment: str

    def __post_init__(self) -> None:
        try:
            config.load_incluster_config()
        except config.ConfigException:
            config.load_kube_config()
        self.apps = client.AppsV1Api()

    def current_replicas(self) -> int:
        deployment = self.apps.read_namespaced_deployment(self.deployment, self.namespace)
        return int(deployment.spec.replicas or 1)

    def scale(self, replicas: int) -> None:
        body = {"spec": {"replicas": replicas}}
        self.apps.patch_namespaced_deployment_scale(self.deployment, self.namespace, body)
