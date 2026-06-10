from __future__ import annotations

from typing import Any, Dict, List, Protocol


class PromptBuilder(Protocol):
    def build_messages(self, *args: Any, **kwargs: Any) -> List[Dict[str, Any]]:
        ...
