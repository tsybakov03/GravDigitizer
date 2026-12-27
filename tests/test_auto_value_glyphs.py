import numpy as np

from gravdigitizer._auto_value_glyphs import detect


def test_detect_merges_one_unambiguous_fragmented_glyph():
    image=np.full((60,90),255,np.uint8)
    image[2:9,28:35]=0
    image[20:39,10:25]=0
    image[20:28,34:44]=0
    image[29:38,32:40]=0
    image[21:38,45:57]=0

    result=detect(image,angle=0)

    assert len(result["digits"])==3
    assert result["reason"]=="no unique unambiguous leading dash"
    assert result["merged_components"]==[
        {"bbox":(32,20,12,18,152),"source_components":[(34,20,10,8,80),(32,29,8,9,72)]}
    ]


def test_detect_abstains_when_fragment_pairing_is_ambiguous():
    image=np.full((60,90),255,np.uint8)
    image[20:39,10:25]=0
    image[20:28,30:38]=0
    image[20:28,42:50]=0
    image[29:38,32:48]=0
    image[21:38,54:66]=0

    result=detect(image,angle=0)

    assert result["reason"]=="nonunique/merged/fragmented digit components"
    assert result["merged_components"]==[]
