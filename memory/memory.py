from collections import deque

class Memory:
    def __init__(self):
        self.history = deque(maxlen=5)

    def add(self, user, response):
        self.history.append((user, response))

    def get_context(self):
        return "\n".join([f"User: {u}\nAssistant: {r}" for u, r in self.history])

memory = Memory()