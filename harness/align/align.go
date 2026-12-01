// Package align recovers which input lines a trim output kept.
//
// Both trim-1 and trim-2 return the input's own lines in their original order
// and replace each removed run with a marker line "… N lines …" (or
// "… 1 line …"). Walking the output against the input therefore gives the
// kept set exactly, and every kept line is checked for byte equality.
package align

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
)

var markerRE = regexp.MustCompile(`^… (\d+) lines? …$`)

// Kept returns the kept line indices of input as [start, end) ranges.
// It fails if output is not input with some runs replaced by markers.
func Kept(input, output string) ([][2]int, error) {
	in := strings.Split(input, "\n")
	out := strings.Split(output, "\n")
	var ranges [][2]int
	i := 0
	for _, piece := range out {
		if m := markerRE.FindStringSubmatch(piece); m != nil {
			n, err := strconv.Atoi(m[1])
			if err != nil || n <= 0 {
				return nil, fmt.Errorf("bad marker %q", piece)
			}
			i += n
			if i > len(in) {
				return nil, fmt.Errorf("marker runs past input end")
			}
			continue
		}
		if i >= len(in) {
			return nil, fmt.Errorf("output longer than input")
		}
		if in[i] != piece {
			return nil, fmt.Errorf("output line does not match input line %d", i)
		}
		if k := len(ranges); k > 0 && ranges[k-1][1] == i {
			ranges[k-1][1] = i + 1
		} else {
			ranges = append(ranges, [2]int{i, i + 1})
		}
		i++
	}
	if i != len(in) {
		return nil, fmt.Errorf("output covers %d of %d input lines", i, len(in))
	}
	return ranges, nil
}
