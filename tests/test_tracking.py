import unittest
from tracking import Region, TrackMatcher, missing_anchors, interpolate, padded_box


class TrackingTests(unittest.TestCase):
    def test_classes_never_cross(self):
        t=TrackMatcher()
        a=t.assign([Region("FACE",(0,0,20,20))],0)
        b=t.assign([Region("GENITAL",(0,0,20,20))],0.1)
        self.assertFalse(a.keys() & b.keys())

    def test_missing_one_with_other_visible(self):
        t=TrackMatcher()
        a=t.assign([Region("A",(10,10,30,30)),Region("B",(80,80,100,100))],0)
        b=t.assign([Region("B",(81,80,101,100))],0.1)
        c=t.assign([Region("A",(14,10,34,30)),Region("B",(82,80,102,100))],0.2)
        anchors=missing_anchors(b,[{"timestamp":0,"tracks":a}],
                                [{"timestamp":0.2,"tracks":c}],0.1,0.6)
        self.assertEqual(len(anchors),1)
        track_id=next(iter(anchors))
        self.assertEqual(interpolate(a[track_id],c[track_id],0.5).box,(12,10,32,30))

    def test_same_class_two_people(self):
        t=TrackMatcher()
        a=t.assign([Region("A",(10,10,30,30)),Region("A",(100,100,120,120))],0)
        b=t.assign([Region("A",(102,100,122,120))],0.1)
        c=t.assign([Region("A",(12,10,32,30)),Region("A",(104,100,124,120))],0.2)
        self.assertEqual(a.keys(),c.keys())
        self.assertEqual(len(a.keys()-b.keys()),1)

    def test_expiration_and_invalid_boxes(self):
        t=TrackMatcher(ttl=0.4)
        a=t.assign([Region("A",(0,0,20,20))],0)
        b=t.assign([Region("A",(0,0,20,20))],0.5)
        self.assertFalse(a.keys() & b.keys())
        self.assertIsNone(padded_box((0,0,0,20),100,100))
        self.assertEqual(padded_box((0,0,20,20),100,100),(0,0,23,23))

    def test_no_anchors_outside_window(self):
        a={1:Region("A",(0,0,20,20))}
        self.assertEqual(missing_anchors({},[{"timestamp":0,"tracks":a}],
                         [{"timestamp":2,"tracks":a}],1,0.6),{})


if __name__=="__main__":
    unittest.main()
