import os
from typing import Any

import httpx


class ApiError(Exception):
    """Понятная человеку ошибка при обращении к сервису FastAPI."""


class ApiClient:
    def __init__(self, base_url: str | None = None, timeout: float = 10.0):
        url = base_url or os.getenv("API_URL", "http://127.0.0.1:8000")
        self.base_url = url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        url = self.base_url + path
        try:
            with httpx.Client(timeout=self.timeout, trust_env=False) as client:
                response = client.request(method, url, **kwargs)
        except httpx.ConnectError:
            raise ApiError(
                f"Сервер {self.base_url} недоступен. Запустите сервис, см. README."
            ) from None
        except httpx.TimeoutException:
            raise ApiError(
                f"Сервер {self.base_url} не ответил за {self.timeout:.0f} с."
            ) from None
        except httpx.HTTPError as exc:
            raise ApiError(
                f"Ошибка сети при обращении к {self.base_url}: {exc}"
            ) from None

        if response.status_code >= 400:
            try:
                body = response.json()
                detail = body.get("detail", response.text)
            except Exception:
                detail = response.text

            if isinstance(detail, list):
                fields = ", ".join(
                    str(item["loc"][-1]) for item in detail if "loc" in item
                )
                detail = f"неверные поля: {fields}"
            raise ApiError(f"Ошибка {response.status_code}: {detail}")

        return response.json()

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def group_stats(self, name: str) -> dict[str, Any]:
        group = name.strip()
        if not group:
            raise ApiError("Введите имя группы (например, LA или PA).")
        return self._request("GET", f"/groups/{group}/stats")

    def top_features(self, limit: int = 10) -> list[dict[str, Any]]:
        return self._request("GET", "/features/top", params={"limit": limit})

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/predict", json=payload)

    def predict_timeline(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/predict/timeline", json=payload)
