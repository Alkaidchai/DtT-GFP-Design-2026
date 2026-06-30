from gfp_design.pdb_mapping import align_structure_to_reference


def test_structure_alignment_maps_terminal_truncation():
    mapping = align_structure_to_reference("CDEFG", "ABCDEFGH")
    assert mapping == {0: 2, 1: 3, 2: 4, 3: 5, 4: 6}


def test_structure_alignment_maps_internal_gap():
    mapping = align_structure_to_reference("ABDE", "ABCDE")
    assert mapping[0] == 0
    assert mapping[1] == 1
    assert mapping[2] == 3
    assert mapping[3] == 4
