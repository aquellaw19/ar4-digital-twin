(define (domain pick-place)
  (:requirements :strips :typing)
  (:types item box)
  (:predicates
    (on ?o - item)
    (holding ?o - item)
    (in ?o - item ?b - box)
    (gripper-empty))
  (:action pick
    :parameters (?o - item)
    :precondition (and (on ?o) (gripper-empty))
    :effect (and (holding ?o) (not (on ?o)) (not (gripper-empty))))
  (:action place
    :parameters (?o - item ?b - box)
    :precondition (holding ?o)
    :effect (and (in ?o ?b) (gripper-empty) (not (holding ?o)))))
