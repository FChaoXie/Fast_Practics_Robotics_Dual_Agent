"""Exercise the wire protocol without allocating model weights."""
import unittest
from unittest.mock import patch
import socket
import numpy as np
from dual_agent.service import Worker,ServiceModels,ServiceError,_send,_read,_header
from dual_agent.vision_tools import RGBD,LocalModels

class Doubles(LocalModels):
    def __init__(self):
        super().__init__(device="cpu")
    def segment(self,rgb,label,threshold):
        if label=="empty":
            return np.zeros((0,*rgb.shape[:2]),bool), np.array([],dtype=np.float32)
        if label=="fault":
            raise RuntimeError("test")
        return np.stack([rgb[...,0]>50,rgb[...,1]>50]),np.array([.9,.7])
    def refine(self,frame):
        frame.check(True)
        return frame.depth_m+.5

@unittest.skipUnless(hasattr(socket,"AF_UNIX"),"Linux wire protocol")
class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.frame=RGBD(np.arange(75,dtype=np.uint8).reshape(5,5,3),np.ones((5,5),dtype=np.float32),
                        np.array([[10,0,2],[0,10,2],[0,0,1]],dtype=float))
        self.worker=Worker(Doubles())
        self.worker.warm(self.frame)
        self.client=ServiceModels(path="/tmp/not-a-real-endpoint",autostart=False)
        mock=patch("dual_agent.service.rpc",side_effect=self.request)
        mock.start()
        self.addCleanup(mock.stop)
    def request(self,path,meta,body=b""):
        a,b=socket.socketpair()
        with a,b:
            a.settimeout(2)
            b.settimeout(2)
            _send(a,meta,body)
            self.worker.dispatch(b)
            reply=_header(a)
            return reply,_read(a,reply["size"])
    def test_bitpacking_and_depth(self):
        for _ in range(2):
            m,s=self.client.segment(self.frame.rgb,"item")
            self.assertEqual(m.shape,(2,5,5))
            np.testing.assert_array_equal(m[0],self.frame.rgb[...,0]>50)
            np.testing.assert_allclose(s,[.9,.7])
            np.testing.assert_allclose(self.client.refine(self.frame),1.5)
        self.assertEqual(self.worker.counts,{"sam3":2,"lingbot":2})
        self.assertEqual(self.worker.loads,{"sam3":1,"lingbot":1})
    def test_empty_masks(self):
        m,s=self.client.segment(self.frame.rgb,"empty")
        self.assertEqual(m.shape,(0,5,5))
    def test_invalid_size(self):
        with self.assertRaisesRegex(ValueError,"dimensions"):
            self.request(None,{"op":"sam3","instance":self.worker.instance,"h":10000,"w":3})
    def test_unknown_operation(self):
        with self.assertRaisesRegex(ValueError,"operation"):
            self.request(None,{"op":"anything","instance":self.worker.instance})
    def test_mismatch_never_starts_local_model(self):
        self.client.device="cuda"
        with self.assertRaises(ServiceError):
            self.client.refine(self.frame)
        self.assertEqual(self.worker.counts["lingbot"],0)
    def test_refuse_stale_instance(self):
        with self.assertRaisesRegex(ValueError,"expired"):
            self.request(None,{"op":"lingbot","instance":"old"})
