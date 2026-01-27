from abc import ABC, abstractmethod


# Abstract Base Class to make sure all preprocessors have the same interface
class Preprocessor(ABC):
    @abstractmethod
    def modify(self, data):
        pass

    @abstractmethod
    def gen_pipe(self, model):
        pass
