import sys

sys.path.append("./trainers")
from classify_trainers import ClassifyTrainer
from matching_testers import MatchingTester
from matching_trainers import MatchingTrainer
from pairing_trainers import PairingTrainer
from pairingall_testers import GradualPairingAllTester
from rule_based_testers import RDPTester

trainers = {
    "pairing": PairingTrainer,
    "matching": MatchingTrainer,
    "classify": ClassifyTrainer
}

testers = {
    "matching": MatchingTester,
    "pairing_all": GradualPairingAllTester,
    "rule_based": RDPTester
}