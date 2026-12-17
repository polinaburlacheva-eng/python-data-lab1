
import tkinter as tk
from tkinter import ttk
import threading

from src.desktop.client import ApiClient, ApiError


client = ApiClient()


class SteamApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Steam Games Service")
        self.root.geometry("600x650")

        self.create_widgets()

    def create_widgets(self):
        main = ttk.Frame(self.root, padding=10)
        main.pack(fill="both", expand=True)

        ttk.Label(main, text="Параметры игры для предсказания").pack(anchor="w")

        self.fields = {}
        field_names = [
            ("discount", "Скидка"),
            ("dlc_count", "Количество DLC"),
            ("positive", "Положительные отзывы"),
            ("negative", "Отрицательные отзывы"),
            ("achievements", "Достижения"),
            ("average_playtime_forever", "Среднее время игры")
        ]

        for name, label in field_names:
            row = ttk.Frame(main)
            row.pack(fill="x", pady=3)

            ttk.Label(row, text=label, width=28).pack(side="left")

            entry = ttk.Entry(row)
            entry.pack(side="left", fill="x", expand=True)

            self.fields[name] = entry

        ttk.Label(
            main,
            text="Имя группы (True или False)"
        ).pack(anchor="w", pady=(12, 3))

        self.group_entry = ttk.Entry(main)
        self.group_entry.pack(fill="x")

        ttk.Label(main, text="Действия").pack(anchor="w", pady=(12, 3))

        buttons = ttk.Frame(main)
        buttons.pack(fill="x")

        self.buttons = {}

        actions = [
            ("health", "Состояние сервиса", self.check_health),
            ("group_stats", "Статистика группы", self.show_group_stats),
            ("top_features", "Важные признаки", self.show_top_features),
            ("predict", "Предсказать цену", self.predict)
        ]

        for name, text, command in actions:
            button = ttk.Button(buttons, text=text, command=command)
            button.pack(fill="x", pady=3)
            self.buttons[name] = button

        ttk.Label(main, text="Ответ сервиса").pack(anchor="w", pady=(12, 3))

        self.response = tk.Text(main, height=10, wrap="word")
        self.response.pack(fill="both", expand=True)

        self.status = ttk.Label(main, text="Готово")
        self.status.pack(anchor="w", pady=(8, 0))

    def show_result(self, result):
        self.response.delete("1.0", "end")
        self.response.insert("end", str(result))

    def run_request(self, name, action):
        self.buttons[name].config(state="disabled")
        self.status.config(text="Выполняется запрос...")

        def worker():
            try:
                result = action()
                error = None
            except Exception as e:
                result = None
                error = str(e)

            self.root.after(
                0, self.finish_request, name, result, error
            )

        threading.Thread(target=worker, daemon=True).start()

    def finish_request(self, name, result, error):
        self.buttons[name].config(state="normal")

        if error:
            self.show_result(error)
            self.status.config(text="Ошибка")
        else:
            self.show_result(result)
            self.status.config(text="Готово")

    def check_health(self):
        self.run_request("health", client.health)

    def show_group_stats(self):
        name = self.group_entry.get().strip()

        if not name:
            self.show_result("Введите имя группы: True или False")
            return

        self.run_request(
            "group_stats",
            lambda: client.group_stats(name)
        )

    def show_top_features(self):
        self.run_request(
            "top_features",
            lambda: client.top_features(10)
        )

    def predict(self):
        try:
            features = {
                "discount": int(self.fields["discount"].get()),
                "dlc_count": int(self.fields["dlc_count"].get()),
                "positive": int(self.fields["positive"].get()),
                "negative": int(self.fields["negative"].get()),
                "achievements": int(self.fields["achievements"].get()),
                "average_playtime_forever": float(
                    self.fields["average_playtime_forever"].get()
                )
            }
        except ValueError:
            self.show_result("Введите числовые значения во все поля.")
            return

        self.run_request(
            "predict",
            lambda: client.predict(features)
        )


if __name__ == "__main__":
    root = tk.Tk()
    app = SteamApp(root)
    root.mainloop()
