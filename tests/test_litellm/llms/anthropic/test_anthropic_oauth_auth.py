"""
Test OAuth/Bearer token authentication for Anthropic.

This tests the ability to use Claude Code Max subscription OAuth tokens
instead of API keys for authentication with the Anthropic API.
"""

import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

sys.path.insert(
    0, os.path.abspath("../../..")
)  # Adds the parent directory to the system path

from litellm.llms.anthropic.common_utils import AnthropicModelInfo


class TestAnthropicOAuthAuth:
    """Test OAuth authentication for Anthropic API calls."""

    @pytest.fixture
    def model_info(self):
        """Create a fresh AnthropicModelInfo instance."""
        return AnthropicModelInfo()

    def test_get_oauth_token_with_explicit_value(self):
        """Test that explicit oauth_token value takes priority."""
        token = AnthropicModelInfo.get_oauth_token(oauth_token="explicit-token")
        assert token == "explicit-token"

    def test_get_oauth_token_from_env(self):
        """Test that get_oauth_token retrieves token from environment."""
        with patch(
            "litellm.llms.anthropic.common_utils.get_secret_str"
        ) as mock_get_secret:
            mock_get_secret.return_value = "oauth-token-123"
            # Also mock file loading to return None
            with patch.object(
                AnthropicModelInfo, "_load_claude_credentials_file", return_value=None
            ):
                token = AnthropicModelInfo.get_oauth_token()

                assert token == "oauth-token-123"

    def test_get_oauth_token_returns_none_when_not_set(self):
        """Test that get_oauth_token returns None when not configured."""
        with patch(
            "litellm.llms.anthropic.common_utils.get_secret_str"
        ) as mock_get_secret:
            mock_get_secret.return_value = None
            with patch.object(
                AnthropicModelInfo, "_load_claude_credentials_file", return_value=None
            ):
                token = AnthropicModelInfo.get_oauth_token()

                assert token is None

    def test_load_credentials_from_file_claude_ai_oauth_format(self):
        """Test loading credentials from file with claudeAiOauth format."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cred_dir = Path(tmpdir) / ".config" / "claude"
            cred_dir.mkdir(parents=True)
            cred_file = cred_dir / ".credentials.json"
            
            cred_data = {
                "claudeAiOauth": {
                    "accessToken": "file-oauth-token-123",
                    "refreshToken": "refresh-token",
                    "expiresAt": 9999999999
                }
            }
            with open(cred_file, "w") as f:
                json.dump(cred_data, f)
            
            # Mock Path.home() to return our temp directory
            with patch("pathlib.Path.home", return_value=Path(tmpdir)):
                token = AnthropicModelInfo._load_claude_credentials_file()
                
            assert token == "file-oauth-token-123"

    def test_load_credentials_from_file_simple_format(self):
        """Test loading credentials from file with simple accessToken format."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cred_dir = Path(tmpdir) / ".config" / "claude"
            cred_dir.mkdir(parents=True)
            cred_file = cred_dir / ".credentials.json"
            
            cred_data = {"accessToken": "simple-token-456"}
            with open(cred_file, "w") as f:
                json.dump(cred_data, f)
            
            with patch("pathlib.Path.home", return_value=Path(tmpdir)):
                token = AnthropicModelInfo._load_claude_credentials_file()
                
            assert token == "simple-token-456"

    def test_load_credentials_file_not_found(self):
        """Test that missing credentials file returns None."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("pathlib.Path.home", return_value=Path(tmpdir)):
                token = AnthropicModelInfo._load_claude_credentials_file()
                
            assert token is None

    def test_oauth_token_priority_explicit_over_env_over_file(self):
        """Test that explicit token > env var > file."""
        # Explicit should win over everything
        token = AnthropicModelInfo.get_oauth_token(oauth_token="explicit")
        assert token == "explicit"
        
        # Env var should win over file
        with patch(
            "litellm.llms.anthropic.common_utils.get_secret_str"
        ) as mock_get_secret:
            mock_get_secret.return_value = "from-env"
            with patch.object(
                AnthropicModelInfo, "_load_claude_credentials_file", return_value="from-file"
            ):
                token = AnthropicModelInfo.get_oauth_token()
                assert token == "from-env"
        
        # File should be used when no env var
        with patch(
            "litellm.llms.anthropic.common_utils.get_secret_str"
        ) as mock_get_secret:
            mock_get_secret.return_value = None
            with patch.object(
                AnthropicModelInfo, "_load_claude_credentials_file", return_value="from-file"
            ):
                token = AnthropicModelInfo.get_oauth_token()
                assert token == "from-file"

    def test_get_anthropic_headers_with_oauth_token(self, model_info):
        """Test that OAuth token results in Authorization: Bearer header."""
        headers = model_info.get_anthropic_headers(
            api_key="sk-api-key-unused",
            oauth_token="oauth-token-123",
        )

        # Should use Authorization: Bearer header
        assert "Authorization" in headers
        assert headers["Authorization"] == "Bearer oauth-token-123"
        # Should NOT have x-api-key when using OAuth
        assert "x-api-key" not in headers

    def test_get_anthropic_headers_with_api_key_only(self, model_info):
        """Test that API key results in x-api-key header when no OAuth token."""
        headers = model_info.get_anthropic_headers(
            api_key="sk-api-key-456",
            oauth_token=None,
        )

        # Should use x-api-key header
        assert "x-api-key" in headers
        assert headers["x-api-key"] == "sk-api-key-456"
        # Should NOT have Authorization when using API key
        assert "Authorization" not in headers

    def test_get_anthropic_headers_oauth_takes_priority(self, model_info):
        """Test that OAuth token takes priority over API key when both provided."""
        headers = model_info.get_anthropic_headers(
            api_key="sk-api-key-456",
            oauth_token="oauth-token-123",
        )

        # OAuth should win - Authorization header present
        assert "Authorization" in headers
        assert headers["Authorization"] == "Bearer oauth-token-123"
        # x-api-key should NOT be present
        assert "x-api-key" not in headers

    def test_validate_environment_with_oauth_token(self, model_info):
        """Test validate_environment accepts OAuth token without API key."""
        with patch.object(
            AnthropicModelInfo, "get_oauth_token", return_value="oauth-token-123"
        ):
            headers = model_info.validate_environment(
                headers={},
                model="claude-3-5-sonnet-20241022",
                messages=[{"role": "user", "content": "Hello"}],
                optional_params={},
                litellm_params={},
                api_key=None,  # No API key!
            )

            # Should have Authorization header with Bearer token
            assert "Authorization" in headers
            assert headers["Authorization"] == "Bearer oauth-token-123"
            # Should NOT have x-api-key
            assert headers.get("x-api-key") == ""  # Empty string fallback

    def test_validate_environment_with_api_key(self, model_info):
        """Test validate_environment uses API key when no OAuth token."""
        with patch.object(AnthropicModelInfo, "get_oauth_token", return_value=None):
            headers = model_info.validate_environment(
                headers={},
                model="claude-3-5-sonnet-20241022",
                messages=[{"role": "user", "content": "Hello"}],
                optional_params={},
                litellm_params={},
                api_key="sk-api-key-456",
            )

            # Should have x-api-key header
            assert "x-api-key" in headers
            assert headers["x-api-key"] == "sk-api-key-456"
            # Should NOT have Authorization header
            assert "Authorization" not in headers

    def test_validate_environment_raises_error_when_no_credentials(self, model_info):
        """Test validate_environment raises error when neither OAuth token nor API key."""
        import litellm

        with patch.object(AnthropicModelInfo, "get_oauth_token", return_value=None):
            with pytest.raises(litellm.AuthenticationError) as exc_info:
                model_info.validate_environment(
                    headers={},
                    model="claude-3-5-sonnet-20241022",
                    messages=[{"role": "user", "content": "Hello"}],
                    optional_params={},
                    litellm_params={},
                    api_key=None,
                )

            # Error message should mention both auth methods
            assert "ANTHROPIC_OAUTH_TOKEN" in str(exc_info.value)
            assert "ANTHROPIC_API_KEY" in str(exc_info.value)

    def test_headers_include_standard_anthropic_headers(self, model_info):
        """Test that standard headers are included regardless of auth method."""
        headers = model_info.get_anthropic_headers(
            api_key="sk-api-key",
            oauth_token="oauth-token",
        )

        # Standard headers should always be present
        assert headers["anthropic-version"] == "2023-06-01"
        assert headers["accept"] == "application/json"
        assert headers["content-type"] == "application/json"

