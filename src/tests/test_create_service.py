"""Tests for scripts/create_service.py with AWS mocked."""

from unittest.mock import MagicMock

import boto3
import pytest
from botocore.validate import validate_parameters

from scripts import create_service

ENV = {"QDRANT_URL": "https://example", "AWS_SECRET_ACCESS_KEY": "nope"}


def test_request_matches_the_aws_api_model() -> None:
    client = boto3.client("ecs", region_name="ap-southeast-2")
    shape = client.meta.service_model.operation_model(
        "CreateExpressGatewayService"
    ).input_shape

    validate_parameters(create_service.build_request("123", "v2", ENV), shape)


def test_request_keeps_secrets_out_of_settings() -> None:
    request = create_service.build_request("123", "v2", ENV)

    container = request["primaryContainer"]
    assert container["environment"] == [
        {"name": "QDRANT_URL", "value": "https://example"}
    ]
    assert "nope" not in str(request)
    assert len(container["secrets"]) == len(create_service.SECRET_NAMES)


def test_main_creates_cluster_and_service(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    client = MagicMock()
    client.get_caller_identity.return_value = {"Account": "123"}
    client.create_express_gateway_service.return_value = {
        "service": {"serviceArn": "arn:service"}
    }
    monkeypatch.setattr(create_service.boto3, "client", lambda *_, **__: client)
    monkeypatch.setattr(create_service, "dotenv_values", lambda _: ENV)

    create_service.main("v2")

    client.create_cluster.assert_called_once_with(clusterName="default")
    assert "arn:service" in capsys.readouterr().out
