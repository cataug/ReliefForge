"""Cooperative epoch-boundary handoff, without altering training hyperparameters."""
import signal
from .core import atomic_json


class YieldTraining(Exception):
    pass


class Control:
    def __init__(self,progress):
        self.progress=progress
        self.requested=False
        self.reason="checkpoint handoff requested"

    def install(self):
        signal.signal(signal.SIGUSR1,self.request)

    def request(self,*unused):
        self.requested=True

    def update(self,**values):
        atomic_json(self.progress,values)

    def check(self):
        if self.requested:raise YieldTraining(self.reason)
