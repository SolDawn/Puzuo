"""Read one hidden vector per question from a joint prompt."""


class QuestionAnchor:
    interface_version = 1
    supports_packed = False

    def read_questions(self, hidden, positions):
        return hidden[positions[:, 0], positions[:, 1]]


COMPONENTS = {"question-anchor": QuestionAnchor}
