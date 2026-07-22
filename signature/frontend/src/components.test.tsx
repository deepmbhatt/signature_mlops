import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { DecisionBadge } from './components'

describe('DecisionBadge', () => {
  it('uses non-accusatory wording', () => {
    render(<DecisionBadge decision="no_match" />)
    expect(screen.getByText('No match')).toBeInTheDocument()
    expect(screen.queryByText(/forged/i)).not.toBeInTheDocument()
  })
})
