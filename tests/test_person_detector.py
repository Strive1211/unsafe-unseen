import unittest
import numpy as np
from person_detector import affected_faces, unique_owner, decode_people


class AssociationTests(unittest.TestCase):
    def test_only_affected_person_face(self):
        people=[(0,0,100,200),(110,0,210,200)]
        faces=[(20,10,60,50),(130,10,170,50)]
        self.assertEqual(affected_faces([(20,100,60,130)], faces, people), [0])

    def test_overlapping_bodies_are_ambiguous(self):
        people=[(0,0,100,200),(20,0,120,200)]
        self.assertIsNone(unique_owner((30,80,60,110), people))
        self.assertEqual(affected_faces([(30,80,60,110)], [(10,10,35,35)], people), [])

    def test_multiple_faces_in_one_box_are_ambiguous(self):
        self.assertEqual(affected_faces([(10,100,30,120)],
                                        [(10,5,30,25),(70,5,90,25)],
                                        [(0,0,100,200)]), [])

    def test_no_person_does_not_fallback_to_nearest_face(self):
        self.assertEqual(affected_faces([(10,100,30,120)], [(10,5,30,25)], []), [])

    def test_multiple_affected_people(self):
        people=[(0,0,100,200),(110,0,210,200)]
        self.assertEqual(affected_faces([(20,100,60,130),(130,100,170,130)],
                                        [(20,10,60,50),(130,10,170,50)], people), [0,1])


class DecodeTests(unittest.TestCase):
    def test_decode_person_only_and_nms(self):
        output=np.zeros((1,8400,85),dtype=np.float32)
        # Stride 8 grid (0,0), center=(80,80), dimensions=(80,128).
        for i in (0,1):
            output[0,i,:4]=[10-i,10,np.log(10),np.log(16)]
            output[0,i,4:6]=[0.95,0.9]
        output[0,2,:4]=[30,20,2,2]
        output[0,2,4]=0.95
        output[0,2,6]=0.95  # non-person class
        self.assertEqual(decode_people(output,640,640,1), [(40,16,120,144)])

    def test_shape_validation(self):
        with self.assertRaises(ValueError):
            decode_people(np.zeros((1,4,5)),640,640,1)


if __name__=="__main__":
    unittest.main()
