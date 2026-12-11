"""Optimization preserves the legacy ranker's exact ASCII token intersections."""
import random
import re
import unittest
from local_rag.store.sqlite_store import _tokens, _query_token_matches


class LegacyTokenMatchingTests(unittest.TestCase):
    def test_matches_old_intersection_including_boundaries(self):
        rng=random.Random(614)
        terms={'care','caretaker','file','ab12','12','i','x','hotel','room'}
        # Production query terms always have >=2 characters.
        terms={term for term in terms if len(term)>=2}
        pattern=re.compile(r'(?<![a-z0-9])(?:'+'|'.join(re.escape(t) for t in sorted(terms,key=lambda t:(-len(t),t)))+r')(?![a-z0-9])')
        pieces=['CARE','caretaker','scare','files','file','ab12','x12','12','hotel_room',
                'ሰላምfile','I','İ','K','room','careful','file2','other content']
        for _ in range(300):
            text=' '.join(rng.choices(pieces,k=25))
            self.assertEqual(_query_token_matches(text,pattern),_tokens(text)&terms)
        self.assertEqual(_query_token_matches(None,pattern),set())
        self.assertEqual(_query_token_matches('anything',None),set())
