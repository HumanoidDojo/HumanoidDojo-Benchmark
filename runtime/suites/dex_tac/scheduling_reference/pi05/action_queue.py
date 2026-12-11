"""Consume complete action chunks and hold the last target while inference runs."""
import numpy as np


class CompleteActionQueue:
    def __init__(self):
        self.actions=None
        self.next_row=0
        self.prediction_id=None
        self.observation_frame=None
        self.execution_start_frame=None

    @property
    def empty(self):
        return self.actions is None or self.next_row==16

    def accept(self, actions, prediction_id, observation_frame, execution_frame):
        if not self.empty:raise RuntimeError('Cannot replace a partially consumed action chunk')
        if observation_frame>execution_frame:raise ValueError('Future observation')
        if self.prediction_id is not None and prediction_id<=self.prediction_id:raise ValueError('Stale prediction')
        actions=np.asarray(actions)
        if actions.shape!=(16,104) or not np.isfinite(actions).all():raise ValueError('Expected finite [16,104] actions')
        self.actions=actions.copy();self.next_row=0
        self.prediction_id=prediction_id;self.observation_frame=observation_frame
        self.execution_start_frame=execution_frame

    def pop_or_hold(self):
        if self.actions is None:raise RuntimeError('Initial policy prediction is required before control starts')
        if self.empty:return self.actions[15],15,True
        row=self.next_row;self.next_row+=1
        return self.actions[row],row,False
