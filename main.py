BRANCHES = {
    "lab1": "Правая и левая системы координат",
    "lab2": "Статистика по изображению",
}

def main():
    print("Ветка master — общий каркас приложений (src/).")
    print("Задания лежат в отдельных ветках:")
    for branch, title in BRANCHES.items():
        print(f"  git switch {branch}   # {title}")

if __name__ == "__main__":
    main()
