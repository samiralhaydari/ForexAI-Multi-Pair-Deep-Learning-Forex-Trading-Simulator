from abc import ABC, abstractmethod
import pandas as pd

class DataProvider(ABC):
    @abstractmethod
    def fetch(self, pair: str, start, end) -> pd.DataFrame:
        raise NotImplementedError
