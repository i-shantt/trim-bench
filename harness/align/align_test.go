package align

import (
	"reflect"
	"testing"
)

func TestKept(t *testing.T) {
	in := "a\nb\nc\nd\ne"
	cases := []struct {
		out  string
		want [][2]int
	}{
		{"a\nb\nc\nd\ne", [][2]int{{0, 5}}},
		{"a\n… 3 lines …\ne", [][2]int{{0, 1}, {4, 5}}},
		{"… 1 line …\nb\n… 2 lines …\ne", [][2]int{{1, 2}, {4, 5}}},
		{"a\nb\n… 3 lines …", [][2]int{{0, 2}}},
	}
	for _, c := range cases {
		got, err := Kept(in, c.out)
		if err != nil {
			t.Fatalf("%q: %v", c.out, err)
		}
		if !reflect.DeepEqual(got, c.want) {
			t.Errorf("%q: got %v want %v", c.out, got, c.want)
		}
	}
}

func TestKeptRejectsMismatch(t *testing.T) {
	in := "a\nb\nc"
	for _, out := range []string{"a\nx\nc", "a\n… 1 line …", "a\n… 5 lines …", "a\nb\nc\nd"} {
		if _, err := Kept(in, out); err == nil {
			t.Errorf("%q: want error", out)
		}
	}
}
