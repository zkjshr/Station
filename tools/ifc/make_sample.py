#!/usr/bin/env python3
"""Generate a deterministic minimal IFC4 sample for the BIM evacuation pipeline."""
from __future__ import annotations

import os
import ifcopenshell
import ifcopenshell.api

GUIDS = {
    "project": "1Jy1PAwpH83g5ysN2GnSQw",
    "site": "1nh0ienPD4fQIlVRbP5RWt",
    "building": "0Hyr8U_QvBSxpIe3XJDRwJ",
    "storey": "1Zb87XvBHEzvEzsGpdQSnm",
    "wall": "3dZF8Skcb9DA6n8tttl9kj",
    "column": "3COLUMN000000000000001",
    "space": "2CSEfEpAHFVxKsOiAFeAxL",
    "door": "3DOOR00000000000000001",
    "sign": "3SIGN00000000000000001",
}


def _new(model, ifc_class: str, name: str, guid: str, container=None):
    entity = ifcopenshell.api.run("root.create_entity", model, ifc_class=ifc_class, name=name)
    entity.GlobalId = guid
    if container is not None:
        ifcopenshell.api.run("spatial.assign_container", model, relating_structure=container, products=[entity])
    return entity


def main() -> None:
    model = ifcopenshell.api.run("project.create_file")
    project = _new(model, "IfcProject", "Sample Project", GUIDS["project"])
    ifcopenshell.api.run("unit.assign_unit", model, length={"is_metric": True, "raw": "METERS"})

    site = _new(model, "IfcSite", "Sample Site", GUIDS["site"])
    building = _new(model, "IfcBuilding", "Sample Building", GUIDS["building"])
    storey = _new(model, "IfcBuildingStorey", "Ground Floor", GUIDS["storey"])
    ifcopenshell.api.run("aggregate.assign_object", model, relating_object=project, products=[site])
    ifcopenshell.api.run("aggregate.assign_object", model, relating_object=site, products=[building])
    ifcopenshell.api.run("aggregate.assign_object", model, relating_object=building, products=[storey])

    wall = _new(model, "IfcWall", "Platform Wall", GUIDS["wall"], storey)
    column = _new(model, "IfcColumn", "Interior Column", GUIDS["column"], storey)
    space = _new(model, "IfcSpace", "Waiting Hall", GUIDS["space"])
    model.create_entity(
        "IfcRelContainedInSpatialStructure",
        GlobalId=ifcopenshell.guid.new(),
        RelatedElements=[space],
        RelatingStructure=storey,
    )
    door = _new(model, "IfcDoor", "Main Egress Door", GUIDS["door"], storey)
    sign_proxy = _new(model, "IfcFurniture", "Evacuation Sign Main", GUIDS["sign"], storey)

    door_pset = ifcopenshell.api.run("pset.add_pset", model, product=door, name="Pset_EvacExit")
    ifcopenshell.api.run("pset.edit_pset", model, pset=door_pset, properties={"IsEgressExit": True, "EffectiveWidth": 1.8})
    sign_pset = ifcopenshell.api.run("pset.add_pset", model, product=sign_proxy, name="Pset_EvacSign")
    ifcopenshell.api.run("pset.edit_pset", model, pset=sign_pset, properties={"Adjustable": True, "DefaultExitId": "exit_main"})

    os.makedirs("stages/ifc_sample", exist_ok=True)
    model.write("stages/ifc_sample/sample.ifc")
    print("wrote stages/ifc_sample/sample.ifc")


if __name__ == "__main__":
    main()
