import json

from tests.integration.test_utils import normalize_trajectory


def test_normalize_trajectory_drops_stale_prompt_echo_before_step_command():
    trajectory = {
        "steps": [
            {
                "source": "agent",
                "message": json.dumps(
                    {
                        "commands": [
                            {"keystrokes": "echo 'test1' > test_dir/file1.txt\n"}
                        ]
                    }
                ),
                "observation": {
                    "results": [
                        {
                            "content": (
                                "New Terminal Output:\n\n"
                                "root@abcdef123456:/app# mkdir test_dir\n"
                                "root@abcdef123456:/app# "
                                "echo 'test1' > test_dir/file1.txt\n\n"
                            )
                        }
                    ]
                },
            }
        ]
    }

    normalized = normalize_trajectory(trajectory)

    assert normalized["steps"][0]["observation"]["results"][0]["content"] == (
        "New Terminal Output:\n\n"
        "root@CONTAINER_ID:/app# echo 'test1' > test_dir/file1.txt\n\n"
    )
