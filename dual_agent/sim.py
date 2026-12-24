"""Synthetic camera and virtual viewpoints. No path in this module contacts hardware."""
from dataclasses import replace
from time import monotonic
import numpy as np
from .config import CONFIG
from .ports import Snapshot, Frame, Ticket, Receipt, ForceSample

PREVIEW = CONFIG.recipes.preview

class VirtualStation:
    SENSORS=("normal","partial","bad_depth","dim","empty","ambiguous","transient")
    def __init__(self, *, batch=True, sensor="normal", fault=None, now=monotonic, target_slot=3,
                 contact_slot=None):
        if target_slot not in range(4):
            raise ValueError("Invalid simulation view")
        self.target_slot=target_slot
        if contact_slot is not None and contact_slot not in range(4):
            raise ValueError("Invalid simulated contact position")
        self.contact_slot=contact_slot if contact_slot is not None else (target_slot-1 if target_slot else 1)
        self.probe_origin=None
        self.capabilities=frozenset({"observe","preview","simulate","force","probe"} |
                                    ({"checked_route"} if batch else set()))
        self.state=Snapshot("virtual",1,1,1,0,0,permit=True)
        self.captures=0
        self.previews=0
        self.sent=[]
        self.interlocks=0
        self.sensor=sensor
        self.fault=fault
        self.now=now

    def snapshot(self):
        return self.state

    def change(self, **fields):
        self.state=replace(self.state, **fields)

    def capture(self):
        self.captures+=1
        snap=self.snapshot()
        # A single colored target moves toward image center at successive viewpoints.
        color=(215,60,30) if self.sensor!="dim" else (125,60,30)
        rgb=np.zeros((48,80,3),dtype=np.uint8)
        depth=np.full((48,80),np.nan,dtype=np.float32)
        x=40+(self.target_slot-snap.slot)*8
        region=(slice(19,30),slice(x-5,x+6))
        if self.sensor!="empty":
            rgb[region]=color
            depth[region]=0.6
        if self.sensor=="bad_depth" or (self.sensor=="transient" and self.captures==1):
            depth[:]=np.nan
        if self.sensor=="partial":
            depth[19:24,:]=np.nan
        if self.sensor=="ambiguous":
            rgb[4:12,4:12]=color
            depth[4:12,4:12]=0.4
        rgb.setflags(write=False)
        depth.setflags(write=False)
        return Frame(snap,self.captures,self.now(),rgb,depth,(100.,100.,40.,24.))

    def candidate_view(self, origin, xyz_camera_m):
        # The fictitious camera has 100 px focal length and 8 px horizontal change per slot.
        x,y,z=xyz_camera_m
        offset=100*x/z
        target=origin.slot+round(offset/8)
        if (target not in range(4)
                or abs(offset-8*(target-origin.slot)) > PREVIEW.max_horizontal_residual_px
                or abs(100*y/z) > PREVIEW.max_vertical_offset_px):
            return None
        return target

    def candidate_bearing(self,origin,offset_px):
        target=origin.slot+round(offset_px/8)
        return target if target in range(4) and abs(offset_px-8*(target-origin.slot)) <= PREVIEW.max_horizontal_residual_px else None

    def force(self):
        # Dimensionless virtual response. The solver sees the signal, not contact_slot.
        s=self.snapshot()
        error=self.contact_slot-s.slot
        normal=1./(1.+abs(error)) if s.extended else 0.
        lateral=float(np.sign(error)) if s.extended else 0.
        return ForceSample(s,self.now(),normal,lateral)

    def preview_probe(self,origin,destination,kind):
        ticket=self.preview(origin,destination)
        paired=(kind=="probe" and not origin.extended and self.probe_origin is None) or (
                kind=="retreat" and origin.extended and destination==self.probe_origin)
        return replace(ticket,motion=kind,approved=ticket.approved and paired)

    def next_view(self, origin, goal):
        if origin.slot==goal or "checked_route" in self.capabilities:
            return goal
        return origin.slot+(1 if goal>origin.slot else -1)

    def preview(self, origin, destination):
        self.previews+=1
        valid=(self.state==origin and 0<=destination<=3 and self.fault!="blocked"
               and (abs(destination-origin.slot)<=1 or "checked_route" in self.capabilities))
        ticket=Ticket(origin,destination,self.now()+PREVIEW.ticket_ttl_s,valid)
        if self.fault=="changed":
            self.change(scene=self.state.scene+1)
        return ticket

    def submit(self, ticket, action):
        def result(outcome):
            return Receipt(action,outcome,self.state.station,self.state.epoch)
        if (not ticket.approved or ticket.origin!=self.state or self.now()>=ticket.expires
            or not self.state.permit or self.state.occupied or not self.state.healthy
            or action in self.sent or ticket.motion not in ("view","probe","retreat")
            or self.state.extended!=(ticket.motion=="retreat")
            or (ticket.motion=="retreat" and self.probe_origin!=ticket.destination)):
            return result("not_sent")
        self.sent.append(action)
        if self.fault=="false_ack":
            return result("completed")
        if self.fault=="timeout":
            raise TimeoutError("simulated loss after dispatch")
        if ticket.motion=="retreat":
            self.change(extended=False,state_version=self.state.state_version+1)
            self.probe_origin=None
        # Even a grouped request retains a local check at every virtual waypoint.
        while self.state.slot!=ticket.destination:
            self.interlocks+=1
            if self.fault=="interrupted" and self.state.slot==1:
                self.change(healthy=False)
            if not self.state.healthy or self.state.occupied or not self.state.permit:
                return result("unknown")
            self.change(slot=self.state.slot+(1 if self.state.slot<ticket.destination else -1),
                        state_version=self.state.state_version+1)
        if ticket.motion=="probe":
            self.probe_origin=ticket.origin.slot
            self.change(extended=True,state_version=self.state.state_version+1)
        return result("unknown" if self.fault=="lost" else "completed")
