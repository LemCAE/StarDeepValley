"""Skills package exports and default registry helper."""

from stardeep.skills.base import Skill, SkillRegistry, SkillStatus
from stardeep.skills.farming import ParsnipPlot
from stardeep.skills.fishing import BaseFishingSkill, LearnedFishingStub, PDFishing, RuleBasedFishing
from stardeep.skills.primitives import CloseMenuSkill, InteractSkill, MoveToTileSkill, UseToolSkill


def create_default_registry() -> SkillRegistry:
    registry = SkillRegistry()
    registry.register(MoveToTileSkill(), set_active=True)
    registry.register(InteractSkill(), set_active=True)
    registry.register(CloseMenuSkill(), set_active=True)
    registry.register(UseToolSkill(), set_active=True)
    registry.register(ParsnipPlot(), set_active=True)
    registry.register(RuleBasedFishing(), set_active=True)
    registry.register(PDFishing(), set_active=False)
    registry.register(LearnedFishingStub("MLPFishing"), set_active=False)
    registry.register(LearnedFishingStub("PPOFishing"), set_active=False)
    registry.register(LearnedFishingStub("TransformerFishing"), set_active=False)
    return registry


__all__ = [
    "BaseFishingSkill",
    "CloseMenuSkill",
    "InteractSkill",
    "LearnedFishingStub",
    "MoveToTileSkill",
    "PDFishing",
    "ParsnipPlot",
    "RuleBasedFishing",
    "Skill",
    "SkillRegistry",
    "SkillStatus",
    "UseToolSkill",
    "create_default_registry",
]
