import requests


class ApiError(Exception):
    pass


class ApiClient:
    def __init__(self, base_url="http://127.0.0.1:8000"):
        self.base_url = base_url.rstrip("/")

    def _request(self, method, path, **kwargs):
        url = f"{self.base_url}{path}"

        try:
            response = requests.request(method, url, timeout=5, **kwargs)
            response.raise_for_status()
            return response.json()

        except requests.exceptions.ConnectionError:
            raise ApiError(
                f"Не удалось подключиться к {self.base_url}. "
                "Проверьте, запущен ли сервис. "
                "Команду запуска можно найти в README "
                "или выполнить из корня проекта: "
                "python -m uvicorn src.api.main:app --reload"
            )

        except requests.exceptions.Timeout:
            raise ApiError(f"Превышено время ожидания ответа от {url}")

        except requests.exceptions.HTTPError as error:
            raise ApiError(
                f"Ошибка сервиса по адресу {url}: {error}"
            )

    def health(self):
        return self._request("GET", "/health")

    def group_stats(self, name):
        return self._request("GET", f"/groups/{name}/stats")

    def top_features(self, limit=10):
        return self._request("GET", f"/features/top?limit={limit}")

    def predict(self, features):
        return self._request("POST", "/predict", json=features)
