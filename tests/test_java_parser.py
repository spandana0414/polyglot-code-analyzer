from src.java_parser import JavaParseError, parse_java_file

SAMPLE_JAVA = """
package com.example.app.services.catalog.controller;

import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.bind.annotation.GetMapping;

@RestController
public class FilmController {

    private final FilmService filmService;

    public FilmController(FilmService filmService) {
        this.filmService = filmService;
    }

    @GetMapping("/films/{id}")
    public FilmDto getFilm(Long id) {
        if (id == null) {
            throw new IllegalArgumentException("id required");
        }
        return filmService.findById(id);
    }
}
"""

INVALID_JAVA = "this is not { valid java at all !!!"


def test_parses_class_name_and_package():
    facts = parse_java_file("FilmController.java", SAMPLE_JAVA)
    assert len(facts) == 1
    assert facts[0].name == "FilmController"
    assert facts[0].package == "com.example.app.services.catalog.controller"
    assert facts[0].kind == "class"


def test_extracts_method_signature():
    facts = parse_java_file("FilmController.java", SAMPLE_JAVA)
    method_names = [m.name for m in facts[0].methods]
    assert "getFilm" in method_names
    get_film = next(m for m in facts[0].methods if m.name == "getFilm")
    assert "Long id" in get_film.signature
    assert get_film.return_type == "FilmDto"


def test_complexity_score_reflects_branching():
    facts = parse_java_file("FilmController.java", SAMPLE_JAVA)
    get_film = next(m for m in facts[0].methods if m.name == "getFilm")
    # base complexity 1 + one if statement = 2
    assert get_film.complexity_score == 2


def test_annotations_captured():
    facts = parse_java_file("FilmController.java", SAMPLE_JAVA)
    assert "@RestController" in facts[0].annotations


def test_invalid_java_raises_parse_error():
    try:
        parse_java_file("Bad.java", INVALID_JAVA)
        assert False, "expected JavaParseError"
    except JavaParseError:
        pass
